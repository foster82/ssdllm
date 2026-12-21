//! # GGUF File Format Reader
//!
//! GGUF ("GGML Universal File") is the single-file format created by llama.cpp
//! to store everything an LLM needs in one place:
//!
//! ```text
//! ┌────────────────────────────────────────────────────────┐
//! │ Header: magic "GGUF", version, n_tensors, n_kv         │
//! ├────────────────────────────────────────────────────────┤
//! │ Metadata Key-Value pairs                               │
//! │   - Architecture hyperparams (layers, heads, dim, ...) │
//! │   - Tokenizer vocabulary, scores, special token IDs    │
//! ├────────────────────────────────────────────────────────┤
//! │ Tensor Info table                                      │
//! │   - Name ("blk.0.attn_q.weight"), shape, dtype, offset │
//! ├────────────────────────────────────────────────────────┤
//! │ Padding to 32-byte alignment                           │
//! ├────────────────────────────────────────────────────────┤
//! │ Raw Tensor Data (gigabytes of quantized weights)       │
//! └────────────────────────────────────────────────────────┘
//! ```
//!
//! We open the file with `memmap2::Mmap`, which asks the OS to map the file
//! directly into our virtual address space. Reading a tensor doesn't copy it
//! into a heap `Vec` — it just returns a `&[u8]` slice pointing straight at
//! the mapped pages. When we later build our async NVMe streamer, we'll
//! replace this passive OS paging with explicit double-buffered reads.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// Quantization / data types used by GGML/GGUF tensors.
///
/// Notice how quantized types store weights in **blocks** (e.g. 32 weights per
/// block for Q8_0) with a shared scale factor. That's how a 1.1B parameter
/// model shrinks from 4.4 GB (F32) down to 1.17 GB (Q8_0) or ~0.6 GB (Q4_0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    Unknown = 999,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            _ => Self::Unknown,
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` for computing tensor byte sizes.
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (32, 18),   // 2B f16 scale + 16B (32 x 4-bit)
            Self::Q4_1 => (32, 20),   // 2B scale + 2B min + 16B
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),   // 2B f16 scale + 32B (32 x i8)
            Self::Q8_1 => (32, 36),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Q8_K => (256, 292),
            Self::Unknown => (1, 0),
        }
    }
}

/// A typed metadata value stored in the GGUF header.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) => u32::try_from(v).ok(),
            Self::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Metadata for a single weight tensor inside the GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGML order: `dims[0]` is the innermost (contiguous) axis.
    /// For a 2D weight matrix `[in_features, out_features]`, each row has
    /// `dims[0]` elements and there are `dims[1]` rows.
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Byte offset from the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn byte_size(&self) -> usize {
        let (block_elems, block_bytes) = self.dtype.block_layout();
        let n = self.n_elements();
        assert!(
            n % block_elems == 0,
            "tensor {} has {} elements, not divisible by block size {}",
            self.name,
            n,
            block_elems
        );
        (n / block_elems) * block_bytes
    }
}

/// A parsed, memory-mapped GGUF model file.
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_data_offset: usize,
    mmap: Mmap,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open {}: {}", path.as_ref().display(), e))?;
        // SAFETY: We treat the mapped file as immutable and assume nothing
        // truncates the model file while we're running inference.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("Failed to mmap file: {}", e))?;

        let mut cur = Cursor::new(&mmap);

        // 1. Magic bytes: must be "GGUF"
        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(format!("Not a GGUF file (magic = {:?})", magic));
        }

        // 2. Header counts
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version: {}", version));
        }
        let tensor_count = cur.read_u64()? as usize;
        let metadata_kv_count = cur.read_u64()? as usize;

        // 3. Metadata key-value pairs
        let mut metadata = HashMap::with_capacity(metadata_kv_count);
        for _ in 0..metadata_kv_count {
            let key = cur.read_string()?;
            let val_type = cur.read_u32()?;
            let val = read_metadata_value(&mut cur, val_type)?;
            metadata.insert(key, val);
        }

        // 4. Tensor info table
        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let dtype = GgmlType::from_u32(cur.read_u32()?);
            let offset = cur.read_u64()?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                },
            );
        }

        // 5. Align cursor up to `general.alignment` (default 32 bytes) to find
        // where the raw tensor bytes begin.
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as usize;
        let tensor_data_offset = (cur.pos + alignment - 1) / alignment * alignment;

        Ok(Self {
            version,
            metadata,
            tensors,
            tensor_data_offset,
            mmap,
        })
    }

    /// Returns a zero-copy byte slice into the memory-mapped file for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor: {}", name))?;
        let start = self.tensor_data_offset + info.offset as usize;
        let end = start + info.byte_size();
        if end > self.mmap.len() {
            return Err(format!(
                "Tensor {} out of bounds ({}..{} > {})",
                name,
                start,
                end,
                self.mmap.len()
            ));
        }
        Ok((info, &self.mmap[start..end]))
    }

    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn get_u32(&self, key: &str) -> Result<u32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| format!("Missing or non-u32 metadata key: {}", key))
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("Missing or non-f32 metadata key: {}", key))
    }

    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Missing or non-string metadata key: {}", key))
    }
}

/// Tiny bounds-checked little-endian binary reader over `&[u8]`.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "Unexpected EOF at offset {} (needed {} bytes)",
                self.pos, n
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_metadata_value(cur: &mut Cursor, val_type: u32) -> Result<MetadataValue, String> {
    match val_type {
        0 => Ok(MetadataValue::U8(cur.read_u8()?)),
        1 => Ok(MetadataValue::I8(cur.read_i8()?)),
        2 => Ok(MetadataValue::U16(cur.read_u16()?)),
        3 => Ok(MetadataValue::I16(cur.read_i16()?)),
        4 => Ok(MetadataValue::U32(cur.read_u32()?)),
        5 => Ok(MetadataValue::I32(cur.read_i32()?)),
        6 => Ok(MetadataValue::F32(cur.read_f32()?)),
        7 => Ok(MetadataValue::Bool(cur.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(cur.read_string()?)),
        9 => {
            let elem_type = cur.read_u32()?;
            let len = cur.read_u64()? as usize;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_metadata_value(cur, elem_type)?);
            }
            Ok(MetadataValue::Array(items))
        }
        10 => Ok(MetadataValue::U64(cur.read_u64()?)),
        11 => Ok(MetadataValue::I64(cur.read_i64()?)),
        12 => Ok(MetadataValue::F64(cur.read_f64()?)),
        other => Err(format!("Unknown GGUF metadata value type: {}", other)),
    }
}

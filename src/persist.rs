//! Serde support (the `serde` feature): a fitted matcher written out and read back, so a large
//! corpus is indexed once and not at every start.
//!
//! The inverted index is a few long arrays of numbers. A self-describing format would write them
//! an element at a time; here each goes out as one byte string (little-endian), which a format
//! with a bytes type (`MessagePack`, bincode, CBOR, postcard) copies whole.
use crate::Chunk;
use serde::de::{Error, SeqAccess, Visitor};
use serde::{Deserializer, Serializer};
use std::marker::PhantomData;
use std::sync::Arc;

/// A number, or a small struct of numbers, of a fixed width in bytes.
pub(crate) trait Packed: Sized {
    const WIDTH: usize;
    fn pack(&self, out: &mut Vec<u8>);
    /// `bytes` is `WIDTH` long.
    fn unpack(bytes: &[u8]) -> Option<Self>;
}

macro_rules! packed_number {
    ($($t:ty),*) => {$(
        impl Packed for $t {
            const WIDTH: usize = size_of::<$t>();
            fn pack(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn unpack(bytes: &[u8]) -> Option<Self> {
                Some(<$t>::from_le_bytes(bytes.try_into().ok()?))
            }
        }
    )*};
}
packed_number!(u8, u16, u32, u64, f64);

/// Eight bytes whatever the platform's own width.
impl Packed for usize {
    const WIDTH: usize = 8;
    fn pack(&self, out: &mut Vec<u8>) {
        (*self as u64).pack(out);
    }
    fn unpack(bytes: &[u8]) -> Option<Self> {
        usize::try_from(u64::unpack(bytes)?).ok()
    }
}

impl Packed for Chunk {
    const WIDTH: usize = 8;
    fn pack(&self, out: &mut Vec<u8>) {
        self.id.pack(out);
        self.start.pack(out);
    }
    fn unpack(bytes: &[u8]) -> Option<Self> {
        let (id, start) = bytes.split_at_checked(4)?;
        Some(Chunk {
            id: u32::unpack(id)?,
            start: u32::unpack(start)?,
        })
    }
}

/// `#[serde(with = "persist::packed")]`: a `Vec` of [`Packed`] values as one byte string.
pub(crate) mod packed {
    use super::{Deserializer, Error, Packed, PhantomData, SeqAccess, Serializer, Visitor};

    pub(crate) fn serialize<S: Serializer, T: Packed>(
        values: &[T],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(values.len() * T::WIDTH);
        for value in values {
            value.pack(&mut bytes);
        }
        serializer.serialize_bytes(&bytes)
    }

    fn unpack_all<T: Packed, E: Error>(bytes: &[u8]) -> Result<Vec<T>, E> {
        if !bytes.len().is_multiple_of(T::WIDTH) {
            return Err(E::custom(
                "a packed array of a length its element does not divide",
            ));
        }
        // Of the exact length: a `collect` into a `Result` does not know it, and leaves the array
        // with up to twice the capacity.
        let mut values = Vec::with_capacity(bytes.len() / T::WIDTH);
        for chunk in bytes.chunks_exact(T::WIDTH) {
            values.push(T::unpack(chunk).ok_or_else(|| E::custom("a packed value out of range"))?);
        }
        Ok(values)
    }

    struct PackedVisitor<T>(PhantomData<T>);

    impl<'de, T: Packed> Visitor<'de> for PackedVisitor<T> {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a byte string of packed numbers")
        }

        fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
            unpack_all(bytes)
        }

        /// A format without a bytes type gives them one by one.
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut bytes = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
            while let Some(byte) = seq.next_element::<u8>()? {
                bytes.push(byte);
            }
            unpack_all(&bytes)
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>, T: Packed>(
        deserializer: D,
    ) -> Result<Vec<T>, D::Error> {
        deserializer.deserialize_bytes(PackedVisitor(PhantomData))
    }
}

/// `#[serde(with = "persist::corpus")]`: the shared corpus as a plain sequence of strings. Each
/// matcher writes its own copy, so one read back shares its corpus with no other; a caller with
/// several matchers over one large corpus discards it first
/// ([`TFIDFMatcher::discard_haystack`](crate::TFIDFMatcher::discard_haystack)) and keeps the
/// strings itself.
pub(crate) mod corpus {
    use super::{Arc, Deserializer, Serializer};
    use serde::Deserialize;

    pub(crate) fn serialize<S: Serializer>(
        corpus: &Arc<[Box<str>]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(corpus.iter())
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Arc<[Box<str>]>, D::Error> {
        Vec::<Box<str>>::deserialize(deserializer).map(Arc::from)
    }
}

use byteorder::{LittleEndian, ReadBytesExt};
use ndarray::{Array2, ArrayD, IxDyn};
use std::fs::File;
use std::io::{self, Read};

struct Tensor {
    name: String,
    data: ArrayD<f32>,
}

pub fn read_tensor(file: &mut File) -> io::Result<Tensor> {
    // Read tensor name.
    let name_len = file.read_u32::<LittleEndian>()? as usize;

    let mut name_bytes = vec![0u8; name_len];
    file.read_exact(&mut name_bytes)?;

    let name = String::from_utf8(name_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8"))?;

    // Read shape.
    let ndim = file.read_u32::<LittleEndian>()? as usize;

    let mut shape = Vec::with_capacity(ndim);

    for _ in 0..ndim {
        shape.push(file.read_u32::<LittleEndian>()? as usize);
    }

    // Read number of elements.
    let numel = file.read_u32::<LittleEndian>()? as usize;

    // Read raw f32 data.
    let mut bytes = vec![0u8; numel * 4];
    file.read_exact(&mut bytes)?;

    let mut values = Vec::with_capacity(numel);

    for chunk in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([
            chunk[0],
            chunk[1],
            chunk[2],
            chunk[3],
        ]));
    }

    let data = ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid tensor shape"))?;

    Ok(Tensor { name, data })
}

pub fn load_weights(path: &str) -> io::Result<(Array2<f32>, ndarray::Array1<f32>)> {
    let mut file = File::open(path)?;

    let tensor_count = file.read_u32::<LittleEndian>()?;
    assert_eq!(tensor_count, 2);

    let weight = read_tensor(&mut file)?
        .data
        .into_dimensionality::<ndarray::Ix2>()
        .expect("Expected 2D weight tensor");

    let bias = read_tensor(&mut file)?
        .data
        .into_dimensionality::<ndarray::Ix1>()
        .expect("Expected 1D bias tensor");

    Ok((weight, bias))
}
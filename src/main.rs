use byteorder::{LittleEndian, ReadBytesExt};
use ndarray::{Array2, ArrayD, IxDyn, s};
use std::fs::File;
use std::io::{self, Read};

struct Tensor {
    name: String,
    data: ArrayD<f32>,
}

fn read_tensor(file: &mut File) -> io::Result<Tensor> {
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

fn main() -> io::Result<()> {
    let mut file = File::open("../models/tiny-gpt2/weights.bin")?;

    let tensor_count = file.read_u32::<LittleEndian>()?;

    println!("Tensor count: {tensor_count}");

    let weight = read_tensor(&mut file)?;
    let weight = weight.data.into_dimensionality::<ndarray::Ix2>().expect("Expected 2D array for weights");
    let bias = read_tensor(&mut file)?;
    let bias = bias.data.into_dimensionality::<ndarray::Ix1>().expect("Expected 1D array for bias");

    println!("Weight {:?}", weight);
    println!("Bias {:?}", bias);

    let input : Array2<f32> = Array2::from_shape_vec((3, 2), vec![
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6
    ]).unwrap();

    let qkv = input.dot(&weight) + &bias;

    println!("X shape is {:?}", input.shape());
    println!("qkv shape is {:?}", qkv.shape());
    println!("qkv is {:?}", qkv);

    let q = qkv.slice(s![.., 0..2]);
    let k = qkv.slice(s![.., 2..4]);
    let v = qkv.slice(s![.., 4..6]);

    println!("Q shape is {:?}", q.shape());
    println!("K shape is {:?}", k.shape());
    println!("V shape is {:?}", v.shape());

    println!("Q = {:?}", q);
    println!("K = {:?}", k);
    println!("V = {:?}", v);

    let k_t = k.t();
    let scores = q.dot(&k_t);

    println!("Scores is {:?}", scores);

    let head_dim = weight.shape()[1] as f32;
    let head_dim_sqrt = head_dim.sqrt();

    let scaled_scores = &scores / head_dim_sqrt;

    println!("scaled_scores: {:?}", scaled_scores);

    let m = scaled_scores.shape()[0];

    let mut new_scores : Array2<f32> = Array2::from_elem((m, m), f32::NEG_INFINITY);

    for i in 0..m {
        for j in 0..m {
            if j > i {
                continue;
            }
            new_scores[[i, j]] = scaled_scores[[i, j]];
        }
    }

    println!("new_scores = {:?}", new_scores);

    let mut attention = new_scores.clone();

    let mut denominators : Array2<f32> = Array2::from_elem((m, 1), 0.0);

    for i in 0..m{
        let mut value = 0.0;
        for j in 0..m{
            value = value + new_scores[[i, j]].exp();
        }

        denominators[[i, 0]] = value;
    }

    for i in 0..m{
        let denominator = denominators[[i, 0]];
        for j in 0..m{
            attention[[i, j]] = new_scores[[i, j]].exp() / denominator;
        }
    }

    println!("attention : {:?}", attention);
        
    Ok(())
}
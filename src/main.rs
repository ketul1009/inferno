mod tensor;
mod attention;

use tensor::load_weights;
use attention::{project_qkv, split_qkv, attention_scores, scale_scores, causal_mask, softmax, get_heads};
use ndarray::{Array2};
use std::io;

fn main() -> io::Result<()> {
    let (weight, bias) = load_weights("../models/tiny-gpt2/weights.bin")?;

    let input = Array2::from_shape_vec(
        (3, 2),
        vec![
            0.1, 0.2,
            0.3, 0.4,
            0.5, 0.6,
        ],
    )
    .unwrap();

    // QKV projection
    let qkv = project_qkv(&input, &weight, &bias);

    // Split into Q, K, V
    let (q, k, v) = split_qkv(&qkv);

    // Attention scores
    let scores = attention_scores(&q, &k);

    // Scale
    let scaled_scores = scale_scores(&scores, 1);

    // Causal mask
    let masked_scores = causal_mask(&scaled_scores);

    // Softmax
    let attention = softmax(&masked_scores);

    println!("QKV = {:?}", qkv);
    println!("Q = {:?}", q);
    println!("K = {:?}", k);
    println!("V = {:?}", v);
    println!("Scores = {:?}", scores);
    println!("Scaled scores = {:?}", scaled_scores);
    println!("Masked scores = {:?}", masked_scores);
    println!("Attention = {:?}", attention);

    get_heads(&q.to_owned(), &k.to_owned(), &v.to_owned(), 2, 2);

    Ok(())
}
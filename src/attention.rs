use ndarray::{Array2, s};

pub fn project_qkv(
    input: &Array2<f32>,
    weight: &Array2<f32>,
    bias: &ndarray::Array1<f32>,
) -> Array2<f32> {
    input.dot(weight) + bias
}

pub fn split_qkv(
    qkv: &Array2<f32>,
) -> (
    ndarray::ArrayView2<'_, f32>,
    ndarray::ArrayView2<'_, f32>,
    ndarray::ArrayView2<'_, f32>,
) {
    let q = qkv.slice(s![.., 0..2]);
    let k = qkv.slice(s![.., 2..4]);
    let v = qkv.slice(s![.., 4..6]);

    (q, k, v)
}

pub fn get_heads(
    q: &Array2<f32>,
    k: &Array2<f32>,
    v: &Array2<f32>,
    n_heads: usize,
    hidden_size: usize,
) {
    let head_dim = hidden_size / n_heads;

    for head in 0..n_heads {
        let start = head * head_dim;
        let end = start + head_dim;

        let q_head = q.slice(s![.., start..end]);
        let k_head = k.slice(s![.., start..end]);
        let v_head = v.slice(s![.., start..end]);

        println!("Q Head {head} = {:?}", q_head);
        println!("K Head {head} = {:?}", k_head);
        println!("V Head {head} = {:?}", v_head);
    }
}

pub fn attention_scores(
    q: &ndarray::ArrayView2<f32>,
    k: &ndarray::ArrayView2<f32>,
) -> Array2<f32> {
    q.dot(&k.t())
}

pub fn scale_scores(scores: &Array2<f32>, head_dim: usize) -> Array2<f32> {
    let scale = (head_dim as f32).sqrt();

    scores / scale
}

pub fn causal_mask(scores: &Array2<f32>) -> Array2<f32> {
    let sequence_length = scores.shape()[0];

    let mut masked = scores.clone();

    for i in 0..sequence_length {
        for j in (i + 1)..sequence_length {
            masked[[i, j]] = f32::NEG_INFINITY;
        }
    }

    masked
}

pub fn softmax(scores: &Array2<f32>) -> Array2<f32> {
    let rows = scores.shape()[0];
    let cols = scores.shape()[1];

    let mut result = Array2::zeros((rows, cols));

    for i in 0..rows {
        let mut denominator = 0.0;

        for j in 0..cols {
            denominator += scores[[i, j]].exp();
        }

        for j in 0..cols {
            result[[i, j]] = scores[[i, j]].exp() / denominator;
        }
    }

    result
}
module {
  func.func @main(%ids: tensor<2x8xi32>, %cot: tensor<2x8x16xf32>) -> tensor<32x16xf32> {
    // Negative control for the embedding pullback.
    %zero = stablehlo.constant dense<0.0> : tensor<32x16xf32>
    return %zero : tensor<32x16xf32>
  }
}

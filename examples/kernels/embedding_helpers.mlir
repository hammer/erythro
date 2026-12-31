module {
  func.func private @scatter(%ids: tensor<2x8xi32>, %cot: tensor<2x8x16xf32>) -> tensor<32x16xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<32x16xf32>
    %gradient = "stablehlo.scatter"(%zero, %ids, %cot) <{
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [2], inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0], index_vector_dim = 2>
    }> ({
    ^bb0(%old: tensor<f32>, %incoming: tensor<f32>):
      %sum = stablehlo.add %old, %incoming : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) : (tensor<32x16xf32>, tensor<2x8xi32>, tensor<2x8x16xf32>) -> tensor<32x16xf32>
    return %gradient : tensor<32x16xf32>
  }
  func.func @main(%ids: tensor<2x8xi32>, %g: tensor<2x8x16xbf16>) -> tensor<32x16xbf16> {
    %cot = stablehlo.convert %g : (tensor<2x8x16xbf16>) -> tensor<2x8x16xf32>
    %gradient = func.call @scatter(%ids, %cot) : (tensor<2x8xi32>, tensor<2x8x16xf32>) -> tensor<32x16xf32>
    %table = stablehlo.convert %gradient : (tensor<32x16xf32>) -> tensor<32x16xbf16>
    return %table : tensor<32x16xbf16>
  }
}

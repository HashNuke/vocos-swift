import Foundation
import MLX
import MLXNN

class VocosConvNeXtBlock: Module {
    let norm: LayerNorm
    let dwconv: VocosGroupableConv1d
    let pwconv1: Linear
    let act: GELU
    let pwconv2: Linear
    let gamma: MLXArray

    init(
        dim: Int,
        intermediateDim: Int,
        layerScaleInitValue: Float
    ) {
        self.dwconv = VocosGroupableConv1d(dim, dim, kernelSize: 7, padding: 3, groups: dim)
        self.norm = LayerNorm(dimensions: dim, eps: 1e-6)
        self.pwconv1 = Linear(dim, intermediateDim)
        self.act = GELU()
        self.pwconv2 = Linear(intermediateDim, dim)
        self.gamma = layerScaleInitValue * MLXArray.ones([dim])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var x = dwconv(x)
        x = norm(x)
        x = pwconv1(x)
        x = act(x)
        x = pwconv2(x)
        x = gamma * x
        x = residual + x
        return x
    }
}

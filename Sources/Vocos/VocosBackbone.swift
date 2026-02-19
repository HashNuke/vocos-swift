import Foundation
import MLX
import MLXFast
import MLXNN

class VocosBackbone: Module {
    var embed: Conv1d
    var norm: LayerNorm
    var convnext: [VocosConvNeXtBlock]
    let final_layer_norm: LayerNorm

    init(
        inputChannels: Int,
        dim: Int,
        intermediateDim: Int,
        numLayers: Int,
        layerScaleInitValue: Float? = nil
    ) {
        self.embed = Conv1d(inputChannels: inputChannels, outputChannels: dim, kernelSize: 7, padding: 3)
        self.norm = LayerNorm(dimensions: dim, eps: 1e-6)
        let layerScaleInitValue = layerScaleInitValue ?? 1 / Float(numLayers)
        self.convnext = (0 ..< numLayers).map { _ in VocosConvNeXtBlock(dim: dim, intermediateDim: intermediateDim, layerScaleInitValue: layerScaleInitValue) }
        self.final_layer_norm = LayerNorm(dimensions: dim, eps: 1e-6)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = embed(x)
        x = norm(x)
        for convBlock in convnext {
            x = convBlock(x)
        }
        x = final_layer_norm(x)
        return x
    }
}

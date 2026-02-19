import Foundation
import MLX
import MLXNN


class VocosISTFTHead: Module {
    let nFFT: Int
    let hopLength: Int

    let out: Linear

    init(dim: Int, nFFT: Int, hopLength: Int) {
        self.nFFT = nFFT
        self.hopLength = hopLength
        self.out = Linear(dim, nFFT + 2)
    }

    func callAsFunction(input: MLXArray) -> MLXArray {
        let input = out(input).swappedAxes(1, 2)
        let split = input.split(parts: 2, axis: 1)
        let p = split[1]
        let mag = MLX.exp(split[0])

        let x = MLX.cos(p)
        let y = MLX.sin(p).asImaginary()
        let S = mag * (x + y)

        let audio = istft(
            x: S.squeezed(axis: 0).swappedAxes(0, 1),
            window: hanning(nFFT),
            nperseg: nFFT,
            noverlap: hopLength,
            nfft: nFFT
        )
        return audio
    }

    func istft(x: MLXArray, window: MLXArray, nperseg: Int = 256, noverlap: Int? = nil, nfft: Int? = nil) -> MLXArray {
        let nfft = nfft ?? nperseg
        let noverlap = noverlap ?? nfft
        let t = [(x.shape[0] - 1) * noverlap + nperseg]
        let reconstructed = MLX.zeros(t)
        let window_sum = MLX.zeros(t)

        for i in 0 ..< x.shape[0] {
            // inverse FFT of each frame
            let frame_time = MLXFFT.irfft(x[i])

            // get the position in the time-domain signal to add the frame
            let start = i * noverlap
            let end = start + nperseg

            // overlap-add the inverse transformed frame, scaled by the window
            reconstructed[start ..< end] = reconstructed[start ..< end] + (frame_time * window)
            window_sum[start ..< end] = window_sum[start ..< end] + window
        }

        // normalize by the sum of the window values
        return MLX.where(window_sum .!= 0, reconstructed / window_sum, reconstructed)
    }
}

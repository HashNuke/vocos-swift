import AVFoundation
import Foundation
import MLX

public struct AudioUtilities {
    enum AudioError: Error {
        case unableToLoadAudioFile
        case unableToSaveAudioFile
    }

    public static func loadAudioFile(url: URL) throws -> MLXArray {
        let input = try AVAudioFile(forReading: url)
        let frameCount = AVAudioFrameCount(input.length)
        guard
            let inputBuffer = AVAudioPCMBuffer(
                pcmFormat: input.processingFormat, frameCapacity: frameCount)
        else {
            throw AudioError.unableToLoadAudioFile
        }
        try input.read(into: inputBuffer)
        let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: input.processingFormat.sampleRate,
            channels: 1, interleaved: false)!
        let converter = AVAudioConverter(from: input.processingFormat, to: targetFormat)!
        guard
            let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: frameCount)
        else {
            throw AudioError.unableToLoadAudioFile
        }
        try converter.convert(to: outputBuffer, from: inputBuffer)
        let samples = Array(
            UnsafeBufferPointer(
                start: outputBuffer.int16ChannelData![0], count: Int(outputBuffer.frameLength)))
        return MLXArray(converting: samples.map { Double($0) / Double(Int16.max) })
    }

    public static func saveAudioFile(url: URL, samples: MLXArray) throws {
        // Write PCM16 WAV directly (Mono, 24 kHz). This avoids relying on
        // `AVAudioFile` settings combinations that can raise ObjC exceptions
        // (which trap in Swift) on some macOS configurations.
        let sampleRate = 24_000
        let channels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let bytesPerSample = Int(bitsPerSample / 8)

        let floats = samples.asArray(Float.self)
        let numSamples = floats.count
        let subchunk2Size = numSamples * bytesPerSample
        let chunkSize = 4 + (8 + 16) + (8 + subchunk2Size)

        func le16(_ x: UInt16) -> Data {
            var v = x.littleEndian
            return Data(bytes: &v, count: 2)
        }
        func le32(_ x: UInt32) -> Data {
            var v = x.littleEndian
            return Data(bytes: &v, count: 4)
        }

        var data = Data()
        data.reserveCapacity(44 + subchunk2Size)

        data.append(contentsOf: [0x52, 0x49, 0x46, 0x46]) // "RIFF"
        data.append(le32(UInt32(chunkSize)))
        data.append(contentsOf: [0x57, 0x41, 0x56, 0x45]) // "WAVE"

        data.append(contentsOf: [0x66, 0x6D, 0x74, 0x20]) // "fmt "
        data.append(le32(16)) // PCM fmt chunk size
        data.append(le16(1)) // audio format = PCM
        data.append(le16(channels))
        data.append(le32(UInt32(sampleRate)))
        let byteRate = UInt32(sampleRate) * UInt32(channels) * UInt32(bitsPerSample) / 8
        data.append(le32(byteRate))
        let blockAlign = UInt16(Int(channels) * bytesPerSample)
        data.append(le16(blockAlign))
        data.append(le16(bitsPerSample))

        data.append(contentsOf: [0x64, 0x61, 0x74, 0x61]) // "data"
        data.append(le32(UInt32(subchunk2Size)))

        let scale = Float(Int16.max)
        var pcm = Data(count: subchunk2Size)
        pcm.withUnsafeMutableBytes { raw in
            let dst = raw.bindMemory(to: Int16.self)
            precondition(dst.count >= numSamples)
            for i in 0..<numSamples {
                let x = floats[i]
                let finite = x.isFinite ? x : 0.0
                let clamped = max(-1.0, min(1.0, finite))
                let scaled = (clamped * scale).rounded()
                let i16 = Int16(max(Float(Int16.min), min(Float(Int16.max), scaled)))
                dst[i] = i16.littleEndian
            }
        }
        data.append(pcm)

        try data.write(to: url)
    }
}

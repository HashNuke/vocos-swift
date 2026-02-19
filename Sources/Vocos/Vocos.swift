import Foundation
import MLX
import MLXNN
import Hub

public class Vocos: Module {
    enum VocosError: Error {
        case unableToLoadModel
    }

    let feature_extractor: VocosMelSpecFeatures
    let backbone: VocosBackbone
    let head: VocosISTFTHead

    init(feature_extractor: VocosMelSpecFeatures, backbone: VocosBackbone, head: VocosISTFTHead) {
        self.feature_extractor = feature_extractor
        self.backbone = backbone
        self.head = head
    }

    public func decode(_ featuresInput: MLXArray) -> MLXArray {
        let x = backbone(featuresInput)
        return head(input: x)
    }

    public func callAsFunction(_ audioInput: MLXArray) -> MLXArray {
        let features = feature_extractor(x: audioInput)
        return decode(features)
    }
}

// pre-trained models

public extension Vocos {
    static func fromPretrained(repoId: String, filterbankURL: URL? = nil) async throws -> Vocos {
        let modelDirectoryURL = try await Hub.snapshot(from: repoId, matching: ["*.safetensors", "*.json", "*.yaml"])
        return try fromPretrained(modelDirectoryURL: modelDirectoryURL, filterbankURL: filterbankURL)
    }

    static func fromPretrained(modelDirectoryURL: URL, filterbankURL: URL? = nil) throws -> Vocos {
        let modelURL = modelDirectoryURL.appendingPathComponent("model.safetensors")
        var modelWeights = try loadArrays(url: modelURL)
        for key in modelWeights.keys where key.hasSuffix("dwconv.weight") || key.hasSuffix("embed.weight") {
            if let weight = modelWeights[key], weight.ndim == 3 {
                modelWeights[key] = weight.transposed(axes: [0, 2, 1])
            }
        }
        for key in modelWeights.keys where key.hasPrefix("feature_extractor.mel_spec.") {
            modelWeights.removeValue(forKey: key)
        }
        for key in modelWeights.keys where key.hasPrefix("head.istft.") {
            modelWeights.removeValue(forKey: key)
        }

        let filterbank: MLXArray
        if let filterbankWeights = modelWeights.removeValue(forKey: "feature_extractor.filterbank") {
            filterbank = filterbankWeights
        } else if let filterbankURL,
                  FileManager.default.fileExists(atPath: filterbankURL.path) {
            filterbank = try MLX.loadArray(url: filterbankURL)
        } else {
            let fallbackURL = modelDirectoryURL.appendingPathComponent("mel_filters.npy")
            guard FileManager.default.fileExists(atPath: fallbackURL.path) else {
                throw VocosError.unableToLoadModel
            }
            filterbank = try MLX.loadArray(url: fallbackURL)
        }
        modelWeights["feature_extractor.filterbank"] = filterbank

        let config = try loadConfig(modelDirectoryURL: modelDirectoryURL)

        let vocos = try fromConfig(config: config, filterbank: filterbank)

        var weights = [String: MLXArray]()
        for (key, value) in modelWeights {
            weights[key] = value
        }
        let parameters = ModuleParameters.unflattened(weights)
        try vocos.update(parameters: parameters, verify: [.all])

        return vocos
    }

    static func fromConfig(config: [String: Any], filterbank: MLXArray) throws -> Vocos {
        var featureExtractor: VocosMelSpecFeatures?

        if let featureExtractorConfig = config["feature_extractor"] as? [String: Any],
           let initArgs = featureExtractorConfig["init_args"] as? [String: Any],
           let sampleRate = initArgs["sample_rate"] as? Int,
           let nFFT = initArgs["n_fft"] as? Int,
           let hopLength = initArgs["hop_length"] as? Int,
           let nMels = initArgs["n_mels"] as? Int {
            featureExtractor = VocosMelSpecFeatures(
                sampleRate: sampleRate,
                nFFT: nFFT,
                hopLength: hopLength,
                nMels: nMels,
                filterbank: filterbank
            )
        }

        var backbone: VocosBackbone?

        if let backboneConfig = config["backbone"] as? [String: Any],
           let initArgs = backboneConfig["init_args"] as? [String: Any],
           let inputChannels = initArgs["input_channels"] as? Int,
           let dim = initArgs["dim"] as? Int,
           let intermediateDim = initArgs["intermediate_dim"] as? Int,
           let numLayers = initArgs["num_layers"] as? Int {
            backbone = VocosBackbone(
                inputChannels: inputChannels,
                dim: dim,
                intermediateDim: intermediateDim,
                numLayers: numLayers
            )
        }

        var head: VocosISTFTHead?

        if let headConfig = config["head"] as? [String: Any],
           let initArgs = headConfig["init_args"] as? [String: Any],
           let dim = initArgs["dim"] as? Int,
           let nFFT = initArgs["n_fft"] as? Int,
           let hopLength = initArgs["hop_length"] as? Int {
            head = VocosISTFTHead(
                dim: dim,
                nFFT: nFFT,
                hopLength: hopLength
            )
        }

        guard let featureExtractor, let backbone, let head else {
            throw VocosError.unableToLoadModel
        }

        return Vocos(feature_extractor: featureExtractor, backbone: backbone, head: head)
    }

    private static func loadConfig(modelDirectoryURL: URL) throws -> [String: Any] {
        let jsonURL = modelDirectoryURL.appendingPathComponent("config.json")
        if FileManager.default.fileExists(atPath: jsonURL.path) {
            if let config = try JSONSerialization.jsonObject(with: Data(contentsOf: jsonURL)) as? [String: Any] {
                return config
            }
        }

        let yamlURL = modelDirectoryURL.appendingPathComponent("config.yaml")
        if FileManager.default.fileExists(atPath: yamlURL.path) {
            let yamlString = try String(contentsOf: yamlURL)
            if let parsed = parseYAMLConfig(yamlString) {
                return parsed
            }
        }

        throw VocosError.unableToLoadModel
    }

    // Minimal YAML parser for the simple config structure used by Vocos checkpoints.
    private static func parseYAMLConfig(_ contents: String) -> [String: Any]? {
        var result = [String: Any]()
        var currentSection: String?
        var inInitArgs = false

        for rawLine in contents.split(whereSeparator: \.isNewline) {
            let line = String(rawLine)
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") {
                continue
            }

            // Top-level keys (feature_extractor, backbone, head)
            if !line.hasPrefix("  ") {
                currentSection = trimmed.replacingOccurrences(of: ":", with: "")
                inInitArgs = false
                continue
            }

            if trimmed.hasPrefix("init_args:") {
                inInitArgs = true
                continue
            }

            if inInitArgs, let currentSection {
                let parts = trimmed.split(separator: ":", maxSplits: 1)
                guard parts.count == 2 else { continue }
                let key = String(parts[0]).trimmingCharacters(in: .whitespaces)
                let valueString = String(parts[1]).trimmingCharacters(in: .whitespaces)

                let value: Any
                if let intValue = Int(valueString) {
                    value = intValue
                } else if let doubleValue = Double(valueString) {
                    value = doubleValue
                } else {
                    value = valueString
                }

                var sectionDict = (result[currentSection] as? [String: Any]) ?? [:]
                var initArgs = (sectionDict["init_args"] as? [String: Any]) ?? [:]
                initArgs[key] = value
                sectionDict["init_args"] = initArgs
                result[currentSection] = sectionDict
            }
        }

        return result.isEmpty ? nil : result
    }
}

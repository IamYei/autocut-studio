import Foundation
import Vision
import CoreML

struct Job: Decodable {
    let id: Int
    let path: String
}

struct Match: Encodable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
}

struct Result: Encodable {
    let id: Int
    let lines: [Match]
    let error: String?
}

let decoder = JSONDecoder()
let encoder = JSONEncoder()
let useCPU = CommandLine.arguments.contains("--cpu")

@MainActor
func recognize(_ url: URL) async throws -> [Match] {
    if #available(macOS 15.0, *), !useCPU {
        var modern = RecognizeTextRequest(.revision3)
        modern.recognitionLanguages = [.init(identifier: "ko-KR"), .init(identifier: "en-US")]
        modern.usesLanguageCorrection = false
        return try await modern.perform(on: url).compactMap { observation in
            guard let candidate = observation.topCandidates(1).first else { return nil }
            let box = observation.boundingBox.cgRect
            return Match(text: candidate.string, confidence: candidate.confidence, x: box.minX, y: box.midY)
        }
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ko-KR", "en-US"]
    request.usesLanguageCorrection = false
    if useCPU, #available(macOS 14.0, *) {
        for (stage, devices) in try request.supportedComputeStageDevices {
            if let cpu = devices.first(where: { if case .cpu = $0 { return true }; return false }) {
                request.setComputeDevice(cpu, for: stage)
            }
        }
    }
    try VNImageRequestHandler(url: url).perform([request])
    return (request.results ?? []).compactMap { observation in
        guard let candidate = observation.topCandidates(1).first else { return nil }
        let box = observation.boundingBox
        return Match(text: candidate.string, confidence: candidate.confidence, x: box.minX, y: box.midY)
    }
}

while let line = readLine() {
    do {
        let job = try decoder.decode(Job.self, from: Data(line.utf8))
        let result: Result
        do {
            let matches = try await recognize(URL(fileURLWithPath: job.path)).sorted { $0.x < $1.x }
            result = Result(id: job.id, lines: matches, error: nil)
        } catch {
            result = Result(id: job.id, lines: [], error: String(describing: error))
        }
        FileHandle.standardOutput.write(try encoder.encode(result))
        FileHandle.standardOutput.write(Data([10]))
    } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
}

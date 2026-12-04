import Foundation
import Vision
import CoreML

enum JobID: Codable, Sendable {
    case int(Int)
    case string(String)

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let intVal = try? container.decode(Int.self) {
            self = .int(intVal)
            return
        }
        if let strVal = try? container.decode(String.self) {
            self = .string(strVal)
            return
        }
        throw DecodingError.typeMismatch(
            JobID.self,
            DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Expected Int or String job id")
        )
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .int(let intVal):
            try container.encode(intVal)
        case .string(let strVal):
            try container.encode(strVal)
        }
    }
}

struct Job: Decodable, Sendable {
    let id: JobID
    let path: String
}

struct Match: Encodable, Sendable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
}

struct Result: Encodable, Sendable {
    let id: JobID
    let lines: [Match]
    let error: String?
}

let useCPU = CommandLine.arguments.contains("--cpu")

func recognizeURL(_ url: URL, cpuOnly: Bool) async throws -> [Match] {
    if #available(macOS 15.0, *), !cpuOnly {
        var modern = RecognizeTextRequest(.revision3)
        modern.recognitionLanguages = [
            .init(identifier: "ko-KR"),
            .init(identifier: "en-US"),
            .init(identifier: "zh-Hans"),
            .init(identifier: "ja-JP"),
        ]
        modern.usesLanguageCorrection = false
        return try await modern.perform(on: url).compactMap { observation in
            guard let candidate = observation.topCandidates(1).first else { return nil }
            let box = observation.boundingBox.cgRect
            return Match(text: candidate.string, confidence: candidate.confidence, x: box.minX, y: box.midY)
        }
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ko-KR", "en-US", "zh-Hans", "ja-JP"]
    request.usesLanguageCorrection = false
    if cpuOnly, #available(macOS 14.0, *) {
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

func processJob(_ job: Job, cpuOnly: Bool) async -> Result {
    do {
        let matches = try await recognizeURL(URL(fileURLWithPath: job.path), cpuOnly: cpuOnly).sorted { $0.x < $1.x }
        return Result(id: job.id, lines: matches, error: nil)
    } catch {
        return Result(id: job.id, lines: [], error: String(describing: error))
    }
}

let decoder = JSONDecoder()
let encoder = JSONEncoder()
var jobs: [Job] = []
while let line = readLine() {
    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { continue }
    do {
        jobs.append(try decoder.decode(Job.self, from: Data(trimmed.utf8)))
    } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
}

let maxConcurrent = 4
var cursor = 0
await withTaskGroup(of: Result.self) { group in
    while cursor < jobs.count && cursor < maxConcurrent {
        let job = jobs[cursor]
        cursor += 1
        group.addTask { await processJob(job, cpuOnly: useCPU) }
    }
    while let res = await group.next() {
        if let encoded = try? encoder.encode(res) {
            FileHandle.standardOutput.write(encoded)
            FileHandle.standardOutput.write(Data([10]))
        }
        if cursor < jobs.count {
            let nextJob = jobs[cursor]
            cursor += 1
            group.addTask { await processJob(nextJob, cpuOnly: useCPU) }
        }
    }
}

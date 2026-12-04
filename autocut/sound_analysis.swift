import Foundation
import AVFoundation
import SoundAnalysis

final class Observer: NSObject, SNResultsObserving {
    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let result = result as? SNClassificationResult else { return }
        let values = Dictionary(uniqueKeysWithValues: result.classifications.prefix(15).map { ($0.identifier, $0.confidence) })
        let row: [String: Any] = ["start": result.timeRange.start.seconds, "duration": result.timeRange.duration.seconds, "labels": values]
        if let data = try? JSONSerialization.data(withJSONObject: row) {
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data([10]))
        }
    }
    func request(_ request: SNRequest, didFailWithError error: Error) {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
}

let url = URL(fileURLWithPath: CommandLine.arguments[1])
let analyzer = try SNAudioFileAnalyzer(url: url)
let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
request.overlapFactor = 0.25
let observer = Observer()
try analyzer.add(request, withObserver: observer)
analyzer.analyze()

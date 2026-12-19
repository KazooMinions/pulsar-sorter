import Vision
import AppKit
let a = CommandLine.arguments
let img = NSImage(contentsOfFile: a[1])!
var r = NSRect(origin: .zero, size: img.size)
let cg = img.cgImage(forProposedRect: &r, context: nil, hints: nil)!
let q = VNRecognizeTextRequest(); q.recognitionLevel = .accurate; q.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg).perform([q])
for o in q.results ?? [] { let t = o.topCandidates(1)[0]; let b = o.boundingBox
  print(String(format: "%.3f\t%.3f\t%.2f\t", b.minX, 1-b.maxY, t.confidence) + t.string) }

import Foundation
@testable import DeepFindKit

struct FakeTransportError: Error, Equatable {}

/// Test double: queues responses per `"METHOD /path"` and records every request.
actor FakeTransport: HTTPTransport {
    struct Response {
        var status: Int = 200
        var headers: [String: String] = [:]
        var body: Data = Data()
        var lines: [String] = []
        /// Keep the stream open after `lines` until the consumer cancels.
        var endless: Bool = false
        var error: Error?

        init(status: Int = 200, headers: [String: String] = [:], body: Data = Data(),
             lines: [String] = [], endless: Bool = false, error: Error? = nil) {
            self.status = status
            self.headers = headers
            self.body = body
            self.lines = lines
            self.endless = endless
            self.error = error
        }

        static func json(_ object: Any, status: Int = 200) -> Response {
            let data = try! JSONSerialization.data(withJSONObject: object)
            return Response(status: status, headers: ["content-type": "application/json"], body: data)
        }

        static func failure(_ error: Error = FakeTransportError()) -> Response {
            Response(error: error)
        }
    }

    private(set) var requests: [HTTPRequest] = []
    private var queues: [String: [Response]] = [:]

    func on(_ method: String, _ path: String, _ response: Response) {
        queues["\(method) \(path)", default: []].append(response)
    }

    private func next(for request: HTTPRequest) throws -> Response {
        requests.append(request)
        let key = "\(request.method) \(request.url.path)"
        guard var queue = queues[key], !queue.isEmpty else {
            throw UnexpectedRequest(key: key)
        }
        let response = queue.removeFirst()
        queues[key] = queue
        if let error = response.error {
            throw error
        }
        return response
    }

    func send(_ request: HTTPRequest) async throws -> (HTTPResponseHead, Data) {
        let response = try next(for: request)
        return (HTTPResponseHead(status: response.status, headers: response.headers), response.body)
    }

    func openStream(_ request: HTTPRequest) async throws -> (HTTPResponseHead, AsyncThrowingStream<String, Error>) {
        let response = try next(for: request)
        let lines = response.lines.isEmpty && !response.body.isEmpty
            ? String(decoding: response.body, as: UTF8.self).components(separatedBy: "\n")
            : response.lines
        let endless = response.endless
        let stream = AsyncThrowingStream<String, Error> { continuation in
            for line in lines {
                continuation.yield(line)
            }
            if !endless {
                continuation.finish()
            }
        }
        return (HTTPResponseHead(status: response.status, headers: response.headers), stream)
    }

    struct UnexpectedRequest: Error, CustomStringConvertible {
        let key: String
        var description: String { "Unexpected request: \(key)" }
    }
}

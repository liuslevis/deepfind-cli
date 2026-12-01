#if canImport(Darwin)
import Foundation

/// Production transport. Ephemeral and cookie-less: the extension authenticates with
/// `Authorization: Bearer`, and the app reads `Set-Cookie` explicitly (DESIGN_IOS 7.3, 8.5).
public final class URLSessionTransport: HTTPTransport, @unchecked Sendable {
    public let session: URLSession

    public init(configuration: URLSessionConfiguration = URLSessionTransport.makeConfiguration()) {
        session = URLSession(configuration: configuration)
    }

    public static func makeConfiguration() -> URLSessionConfiguration {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpShouldSetCookies = false
        configuration.httpCookieAcceptPolicy = .never
        configuration.urlCache = nil
        configuration.urlCredentialStorage = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 30
        return configuration
    }

    public func send(_ request: HTTPRequest) async throws -> (HTTPResponseHead, Data) {
        let (data, response) = try await session.data(for: Self.urlRequest(request))
        return (Self.head(response), data)
    }

    public func openStream(_ request: HTTPRequest) async throws -> (HTTPResponseHead, AsyncThrowingStream<String, Error>) {
        let (bytes, response) = try await session.bytes(for: Self.urlRequest(request))
        // `AsyncBytes.lines` drops empty lines, which SSE needs to dispatch events,
        // so split on "\n" manually.
        let stream = AsyncThrowingStream<String, Error> { continuation in
            let task = Task {
                var buffer: [UInt8] = []
                do {
                    for try await byte in bytes {
                        if byte == UInt8(ascii: "\n") {
                            continuation.yield(Self.decodeLine(buffer))
                            buffer.removeAll(keepingCapacity: true)
                        } else {
                            buffer.append(byte)
                        }
                    }
                    if !buffer.isEmpty {
                        continuation.yield(Self.decodeLine(buffer))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
        return (Self.head(response), stream)
    }

    static func urlRequest(_ request: HTTPRequest) -> URLRequest {
        var urlRequest = URLRequest(url: request.url)
        urlRequest.httpMethod = request.method
        urlRequest.httpBody = request.body
        urlRequest.httpShouldHandleCookies = false
        for (name, value) in request.headers {
            urlRequest.setValue(value, forHTTPHeaderField: name)
        }
        return urlRequest
    }

    static func head(_ response: URLResponse) -> HTTPResponseHead {
        guard let http = response as? HTTPURLResponse else {
            return HTTPResponseHead(status: 0, headers: [:])
        }
        var headers: [String: String] = [:]
        for (key, value) in http.allHeaderFields {
            if let key = key as? String {
                headers[key.lowercased()] = "\(value)"
            }
        }
        return HTTPResponseHead(status: http.statusCode, headers: headers)
    }

    private static func decodeLine(_ bytes: [UInt8]) -> String {
        var line = String(decoding: bytes, as: UTF8.self)
        if line.hasSuffix("\r") {
            line.removeLast()
        }
        return line
    }
}
#endif

import Foundation

public struct SSEEvent: Equatable, Sendable {
    public let type: String
    public let data: String

    public init(type: String, data: String) {
        self.type = type
        self.data = data
    }

    /// For `error` events: `data.message` from the server envelope
    /// `{"timestamp": …, "data": {"message": …}}`, falling back to the raw data.
    public var errorMessage: String? {
        guard type == "error" else { return nil }
        if let object = try? JSONSerialization.jsonObject(with: Data(data.utf8)) as? [String: Any] {
            if let inner = object["data"] as? [String: Any], let message = inner["message"] as? String, !message.isEmpty {
                return message
            }
            if let message = object["message"] as? String, !message.isEmpty {
                return message
            }
        }
        let trimmed = data.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Unknown server error" : trimmed
    }
}

/// Line-oriented Server-Sent Events parser (subset of the WHATWG spec used by DeepFind).
public struct SSEParser {
    private var eventType: String?
    private var dataLines: [String] = []

    public init() {}

    public mutating func consume(line rawLine: String) -> SSEEvent? {
        let line = rawLine.hasSuffix("\r") ? String(rawLine.dropLast()) : rawLine

        if line.isEmpty {
            defer {
                eventType = nil
                dataLines = []
            }
            guard eventType != nil || !dataLines.isEmpty else {
                return nil
            }
            return SSEEvent(type: eventType ?? "message", data: dataLines.joined(separator: "\n"))
        }

        if line.hasPrefix(":") {
            return nil
        }

        let field: Substring
        var value: Substring
        if let colon = line.firstIndex(of: ":") {
            field = line[..<colon]
            value = line[line.index(after: colon)...]
            if value.hasPrefix(" ") {
                value = value.dropFirst()
            }
        } else {
            field = Substring(line)
            value = ""
        }

        switch field {
        case "event":
            eventType = value.isEmpty ? nil : String(value)
        case "data":
            dataLines.append(String(value))
        default:
            break
        }
        return nil
    }
}

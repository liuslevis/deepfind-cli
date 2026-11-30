// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "DeepFindKit",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "DeepFindKit", targets: ["DeepFindKit"])],
    targets: [
        .target(name: "DeepFindKit"),
        .testTarget(name: "DeepFindKitTests", dependencies: ["DeepFindKit"]),
    ]
)

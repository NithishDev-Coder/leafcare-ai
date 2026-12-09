const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const mobilenet = require("@tensorflow-models/mobilenet");

const weightsDirectory = path.resolve(__dirname, "..", "public", "models", "mobilenet_v2");
const allowedFiles = new Set([
  "model.json",
  "group1-shard1of4.bin",
  "group1-shard2of4.bin",
  "group1-shard3of4.bin",
  "group1-shard4of4.bin",
]);

async function main() {
  const [inputPath, outputPath] = process.argv.slice(2);
  if (!inputPath || !outputPath) {
    throw new Error("Usage: node extract_mobilenet_embeddings.cjs <input.json> <output.json>");
  }
  const input = JSON.parse(fs.readFileSync(inputPath, "utf8"));
  const rawPixels = Buffer.from(input.pixels_base64, "base64");
  const pixelsPerImage = 224 * 224 * 3;
  if (rawPixels.length !== input.count * pixelsPerImage) {
    throw new Error(`Input pixel count does not match ${input.count} RGB images.`);
  }

  const server = http.createServer((request, response) => {
    const fileName = decodeURIComponent(new URL(request.url, "http://localhost").pathname.slice(1));
    if (request.method !== "GET" || !allowedFiles.has(fileName)) {
      response.writeHead(404).end();
      return;
    }
    const filePath = path.join(weightsDirectory, fileName);
    response.writeHead(200, {
      "Content-Type": fileName.endsWith(".json") ? "application/json" : "application/octet-stream",
    });
    fs.createReadStream(filePath).pipe(response);
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });

  try {
    await tf.setBackend("cpu");
    await tf.ready();
    const address = server.address();
    const model = await mobilenet.load({
      version: 2,
      modelUrl: `http://127.0.0.1:${address.port}/model.json`,
      inputRange: [0, 1],
    });
    const pixelValues = new Float32Array(rawPixels.length);
    for (let index = 0; index < rawPixels.length; index += 1) {
      pixelValues[index] = rawPixels[index];
    }
    const features = [];
    for (let index = 0; index < input.count; index += 1) {
      const start = index * pixelsPerImage;
      const image = tf.tensor3d(
        pixelValues.subarray(start, start + pixelsPerImage),
        [224, 224, 3],
      );
      const embedding = model.infer(image, true);
      features.push(Array.from(await embedding.data()));
      image.dispose();
      embedding.dispose();
    }
    fs.writeFileSync(outputPath, JSON.stringify({ features }));
    model.model.dispose();
  } finally {
    await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

const int _modelImageSize = 256;
const String _modelAssetPath = 'assets/models/segmentation.onnx';
const String _modelInputName = 'pixel_values';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Selector imagine',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
      ),
      home: const MyHomePage(title: 'Incarcare imagine'),
    );
  }
}

class MyHomePage extends StatefulWidget {
  const MyHomePage({super.key, required this.title});

  final String title;

  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> {
  final ImagePicker _picker = ImagePicker();
  final OnnxRuntime _onnxRuntime = OnnxRuntime();

  File? _selectedImage;
  OrtSession? _session;
  Uint8List? _resultBytes;
  String _status = 'Loading model...';
  bool _isModelLoading = true;
  bool _isRunning = false;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      final OrtSession session = await _onnxRuntime.createSessionFromAsset(
        _modelAssetPath,
      );

      if (!mounted) {
        await session.close();
        return;
      }

      setState(() {
        _session = session;
        _isModelLoading = false;
        _status = 'Model loaded. Pick an image and run segmentation.';
      });

      debugPrint('ONNX input names: ${session.inputNames}');
      debugPrint('ONNX output names: ${session.outputNames}');
    } catch (error) {
      if (!mounted) {
        return;
      }

      setState(() {
        _isModelLoading = false;
        _status = 'Failed to load model: $error';
      });
    }
  }

  Future<void> _pickImage() async {
    final XFile? image = await _picker.pickImage(source: ImageSource.gallery);

    if (image == null) {
      return;
    }

    setState(() {
      _selectedImage = File(image.path);
      _resultBytes = null;
      _status = 'Image selected. Tap "Run model".';
    });
  }

  Future<void> _runModel() async {
    final File? selectedImage = _selectedImage;
    final OrtSession? session = _session;

    if (selectedImage == null || session == null || _isRunning) {
      return;
    }

    setState(() {
      _isRunning = true;
      _status = 'Running inference...';
    });

    OrtValue? inputTensor;
    Map<String, OrtValue>? outputValues;

    try {
      final Uint8List imageBytes = await selectedImage.readAsBytes();
      final img.Image? decoded = img.decodeImage(imageBytes);

      if (decoded == null) {
        throw Exception('Could not decode selected image.');
      }

      final img.Image resized = img.copyResize(
        decoded,
        width: _modelImageSize,
        height: _modelImageSize,
      );

      final List<double> inputData = _toNchwFloat32(resized);
      final List<int> inputShape = [1, 3, _modelImageSize, _modelImageSize];
      debugPrint('Sending input tensor shape: $inputShape');
      inputTensor = await OrtValue.fromList(inputData, inputShape);

      // Assumption: this exported model expects pixel_values as the input name.
      outputValues = await session.run({_modelInputName: inputTensor});

      // Assumption: we can use the first output tensor and flatten it to a
      // 256x256 mask-like buffer. If the export returns another layout such as
      // [1, 256, 256, 1], flattening still keeps the pixel order adjustable here.
      final OrtValue outputTensor = outputValues.values.first;
      final List<dynamic> rawMask = await outputTensor.asFlattenedList();
      final img.Image maskImage = _maskToNormalizedMaskImage(
        rawMask,
        _modelImageSize,
        _modelImageSize,
      );
      final img.Image resultImage = _applyMaskToOriginal(decoded, maskImage);
      final Uint8List resultPng = Uint8List.fromList(img.encodePng(resultImage));

      if (!mounted) {
        return;
      }

      setState(() {
        _resultBytes = resultPng;
        _status = 'Inference completed.';
      });
    } catch (error) {
      if (!mounted) {
        return;
      }

      setState(() {
        _status = 'Inference failed: $error';
      });
    } finally {
      if (inputTensor != null) {
        await inputTensor.dispose();
      }

      if (outputValues != null) {
        for (final OrtValue value in outputValues.values) {
          await value.dispose();
        }
      }

      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  List<double> _toNchwFloat32(img.Image image) {
    const int width = _modelImageSize;
    const int height = _modelImageSize;
    final List<double> tensor = List<double>.filled(1 * 3 * width * height, 0);

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final img.Pixel pixel = image.getPixel(x, y);
        final int hwIndex = y * width + x;

        tensor[hwIndex] = pixel.r / 255.0;
        tensor[width * height + hwIndex] = pixel.g / 255.0;
        tensor[2 * width * height + hwIndex] = pixel.b / 255.0;
      }
    }

    return tensor;
  }

  img.Image _maskToNormalizedMaskImage(List<dynamic> rawMask, int width, int height) {
    final List<double> values = rawMask
        .map((dynamic value) => (value as num).toDouble())
        .toList();

    final int pixelCount = width * height;
    final List<double> maskValues = values.length >= pixelCount
        ? values.sublist(values.length - pixelCount)
        : List<double>.filled(pixelCount, 0);

    double minValue = maskValues.first;
    double maxValue = maskValues.first;

    for (final double value in maskValues) {
      if (value < minValue) {
        minValue = value;
      }
      if (value > maxValue) {
        maxValue = value;
      }
    }

    final double range = (maxValue - minValue).abs() < 1e-6
        ? 1.0
        : maxValue - minValue;
    final img.Image maskImage = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final double normalized =
            (maskValues[y * width + x] - minValue) / range;
        final int grayscale = (normalized * 255).clamp(0, 255).round();
        maskImage.setPixelRgba(x, y, grayscale, grayscale, grayscale, 255);
      }
    }

    return maskImage;
  }

  img.Image _applyMaskToOriginal(img.Image originalImage, img.Image maskImage) {
    // Resize the model mask back to the original image size before blending,
    // so the final processed image preserves the source aspect ratio.
    final img.Image resizedMask = img.copyResize(
      maskImage,
      width: originalImage.width,
      height: originalImage.height,
      interpolation: img.Interpolation.linear,
    );
    // Smoothing: blur the resized mask slightly so edges look softer and
    // isolated false-positive regions contribute less harshly to the blend.
    img.gaussianBlur(resizedMask, radius: 3);

    final img.Image grayscaleBackground = img.grayscale(originalImage.clone());
    final img.Image composited = img.Image.from(grayscaleBackground);

    for (int y = 0; y < originalImage.height; y++) {
      for (int x = 0; x < originalImage.width; x++) {
        final img.Pixel originalPixel = originalImage.getPixel(x, y);
        final img.Pixel backgroundPixel = grayscaleBackground.getPixel(x, y);
        final img.Pixel maskPixel = resizedMask.getPixel(x, y);

        // Thresholding logic: start blending in the person only after a
        // slightly stricter confidence level to reduce unwanted foreground
        // regions like table edges or glass reflections.
        final double maskValue = maskPixel.r / 255.0;
        final double alpha = ((maskValue - 0.58) / 0.32).clamp(0.0, 1.0);
        final double smoothedAlpha = alpha * alpha * (3 - 2 * alpha);

        // Blending: keep the background grayscale and mix back the original
        // color gradually where the smoothed mask is more confident.
        final int red = _blendChannel(
          backgroundPixel.r.toInt(),
          originalPixel.r.toInt(),
          smoothedAlpha,
        );
        final int green = _blendChannel(
          backgroundPixel.g.toInt(),
          originalPixel.g.toInt(),
          smoothedAlpha,
        );
        final int blue = _blendChannel(
          backgroundPixel.b.toInt(),
          originalPixel.b.toInt(),
          smoothedAlpha,
        );
        composited.setPixelRgba(
          x,
          y,
          red,
          green,
          blue,
          255,
        );
      }
    }

    return composited;
  }

  int _blendChannel(int background, int foreground, double alpha) {
    return (background * (1.0 - alpha) + foreground * alpha)
        .round()
        .clamp(0, 255);
  }

  @override
  void dispose() {
    _session?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        title: Text(widget.title),
      ),
      body: Padding(
        padding: const EdgeInsets.all(24),
        child: ListView(
          children: [
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _pickImage,
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Pick image'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed:
                        _selectedImage != null &&
                            _session != null &&
                            !_isRunning
                        ? _runModel
                        : null,
                    icon: _isRunning
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.play_arrow_rounded),
                    label: const Text('Run model'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 16),
            Text(_status),
            if (_isModelLoading) ...[
              const SizedBox(height: 12),
              const LinearProgressIndicator(),
            ],
            const SizedBox(height: 24),
            const Text(
              'Original image',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 12),
            _PreviewCard(
              child: _selectedImage == null
                  ? const _EmptyState(message: 'No image selected.')
                  : Image.file(_selectedImage!, fit: BoxFit.contain),
            ),
            const SizedBox(height: 24),
            const Text(
              'Processed result',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 12),
            _PreviewCard(
              child: _resultBytes == null
                  ? const _EmptyState(
                      message: 'Processed image will appear here after inference.',
                    )
                  : Image.memory(
                      _resultBytes!,
                      fit: BoxFit.contain,
                      gaplessPlayback: true,
                    ),
            ),
          ],
        ),
      ),
    );
  }
}

class _PreviewCard extends StatelessWidget {
  const _PreviewCard({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 260,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.black12,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.black12),
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(12),
        child: Center(child: child),
      ),
    );
  }
}

class _EmptyState extends StatelessWidget {
  const _EmptyState({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Text(
        message,
        textAlign: TextAlign.center,
        style: Theme.of(context).textTheme.bodyMedium,
      ),
    );
  }
}

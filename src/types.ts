export type PageId = 'home' | 'recognize' | 'draw' | 'performance' | 'how-it-works' | 'about';

export type InvertMode = 'auto' | 'yes' | 'no';

export interface ClassProbability {
  digit: number;
  label: string;
  probability: number;
}

export interface PredictionResponse {
  predicted_digit: number;
  confidence: number;
  probabilities: ClassProbability[];
  low_confidence: boolean;
  warning: string | null;
  invert_applied: boolean;
  invert_mode: InvertMode;
  processed_image_base64: string;
  inference_time_ms: number;
  engine: string;
}

export interface HealthResponse {
  status: string;
  backend: string;
  model_loaded: boolean;
  engine: string;
  model_path: string;
  metrics_available: boolean;
  preview_model_accuracy?: number | null;
  error?: string | null;
}

export interface LayerInfo {
  name: string;
  type: string;
  output_shape: string;
  params: number;
}

export interface ModelInfoResponse {
  name: string;
  architecture: string;
  framework: string;
  dataset: string;
  input_shape: number[];
  class_names: string[];
  total_params: number | null;
  model_loaded: boolean;
  engine: string;
  layers: LayerInfo[];
  summary_lines: string[];
}

export interface ClassificationClassRow {
  precision: number;
  recall: number;
  'f1-score': number;
  support: number;
}

export interface MetricsResponse {
  available: boolean;
  source?: string;
  dataset?: {
    train_samples: number;
    test_samples: number;
    validation_samples?: number;
    image_shape: number[];
    num_classes: number;
    pixel_min: number;
    pixel_max: number;
  };
  epochs?: number;
  batch_size?: number;
  total_params?: number;
  test_accuracy?: number;
  test_loss?: number;
  history?: {
    accuracy: number[];
    val_accuracy: number[];
    loss: number[];
    val_loss: number[];
  };
  confusion_matrix?: number[][];
  classification_report?: Record<string, ClassificationClassRow | number>;
  summary_lines?: string[];
  insights: string[];
  message?: string;
}

export interface MnistDemoDataset {
  size: number;
  count: number;
  labels: number[];
  pixelsBase64: string;
}

export interface PendingSample {
  blob: Blob;
  filename: string;
  actualLabel?: number;
}

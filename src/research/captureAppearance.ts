import type { RGBAImage } from '../core/image';
import { captureDomainRouterModel } from './captureDomainRouterModel';

/** Browser-computable capture descriptor used by the research domain router. */
export function captureAppearanceFeatures(images: readonly RGBAImage[]): number[] {
  if (images.length !== 5) throw new Error('capture appearance expects five images');
  const perImage = images.map((image) => {
    const { width, height, data } = image;
    if (width < 3 || height < 3 || data.length !== width * height * 4) {
      throw new Error('capture appearance received an invalid RGBA image');
    }
    const pixels = width * height;
    const gray = new Uint8Array(pixels);
    const saturation = new Uint8Array(pixels);
    let graySum = 0, graySquareSum = 0, saturationSum = 0, saturationSquareSum = 0;
    for (let pixel = 0, offset = 0; pixel < pixels; pixel++, offset += 4) {
      const red = data[offset], green = data[offset + 1], blue = data[offset + 2];
      const luminance = Math.round(.299 * red + .587 * green + .114 * blue);
      const max = Math.max(red, green, blue), min = Math.min(red, green, blue);
      const sat = max === 0 ? 0 : Math.round((max - min) * 255 / max);
      gray[pixel] = luminance;
      saturation[pixel] = sat;
      graySum += luminance;
      graySquareSum += luminance * luminance;
      saturationSum += sat;
      saturationSquareSum += sat * sat;
    }
    const sortedGray = gray.slice().sort((a, b) => a - b);
    const quantile = (fraction: number) => {
      const position = fraction * (sortedGray.length - 1);
      const lower = Math.floor(position), upper = Math.ceil(position);
      return sortedGray[lower] + (sortedGray[upper] - sortedGray[lower]) * (position - lower);
    };

    let laplacianSum = 0, laplacianSquareSum = 0, edgeCount = 0;
    const reflect = (value: number, size: number) =>
      value < 0 ? -value : value >= size ? 2 * size - value - 2 : value;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const at = (xx: number, yy: number) => gray[reflect(yy, height) * width + reflect(xx, width)];
        const center = at(x, y);
        const laplacian = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * center;
        laplacianSum += laplacian;
        laplacianSquareSum += laplacian * laplacian;
        const gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2 * at(x - 1, y) +
          2 * at(x + 1, y) - at(x - 1, y + 1) + at(x + 1, y + 1);
        const gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) +
          at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
        if (gx * gx + gy * gy > 360 * 360) edgeCount++;
      }
    }
    const grayMean = graySum / pixels;
    const saturationMean = saturationSum / pixels;
    return [Math.log(width), Math.log(height), width / height,
      grayMean, Math.sqrt(Math.max(0, graySquareSum / pixels - grayMean * grayMean)),
      quantile(.05), quantile(.5), quantile(.95),
      saturationMean, Math.sqrt(Math.max(0, saturationSquareSum / pixels - saturationMean * saturationMean)),
      Math.log1p(Math.max(0, laplacianSquareSum / pixels - (laplacianSum / pixels) ** 2)),
      edgeCount / pixels];
  });
  const mean = perImage[0].map((_, feature) =>
    perImage.reduce((sum, view) => sum + view[feature], 0) / perImage.length);
  const deviation = perImage[0].map((_, feature) => {
    const center = mean[feature];
    return Math.sqrt(perImage.reduce((sum, view) => sum + (view[feature] - center) ** 2, 0) / perImage.length);
  });
  return [...mean, ...deviation];
}

/** Return the research router's probability that these captures came from a phone cohort. */
export function predictPhoneCapture(features: readonly number[]): number {
  const model = captureDomainRouterModel;
  if (features.length !== model.featureMean.length ||
      features.some((value) => !Number.isFinite(value))) {
    throw new Error(`capture router expects ${model.featureMean.length} finite features`);
  }
  let logit = model.intercept;
  for (let index = 0; index < features.length; index++) {
    logit += model.weights[index] * ((features[index] - model.featureMean[index]) / model.featureScale[index]);
  }
  return logit >= 0 ? 1 / (1 + Math.exp(-logit)) : Math.exp(logit) / (1 + Math.exp(logit));
}

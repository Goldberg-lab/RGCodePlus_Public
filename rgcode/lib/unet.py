import numpy as np
import cv2
from rgcode.lib.unet_engine import UnetInferenceEngine, load_unet_model

class Unet(object):

    def __init__(self, model_path):
        self.model = load_unet_model(model_path)
        self._engine = UnetInferenceEngine(self.model)
    

    @staticmethod
    def _stitch_predictions(preds_squeezed, right_pad, new_shape, target_shape, orig_shape):
        if preds_squeezed.ndim == 2:
            preds_squeezed = preds_squeezed[np.newaxis, ...]
        p = int(right_pad)
        inner = preds_squeezed[:, p:-p, p:-p] if p > 0 else preds_squeezed
        ny, nx = new_shape
        sh, sw = inner.shape[1], inner.shape[2]
        mon = (
            inner.reshape(ny, nx, sh, sw)
            .transpose(0, 2, 1, 3)
            .reshape(ny * sh, nx * sw)
        )
        h, w = int(target_shape[0]), int(target_shape[1])
        probability_map = np.ascontiguousarray(mon[:h, :w])
        orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
        if probability_map.shape != (orig_h, orig_w):
            probability_map = cv2.resize(probability_map, (orig_w, orig_h))
        return probability_map

    def predict(self, retina, mode="count", threshold=0.99, batch_size=32):          # CHAGE IT TO ACCEPT PLAIN IMAGES ALSO

        # run model prediction via accelerated engine (exact y_zero tile-skipping + batched GPU/XLA)
        preds_squeezed = self._engine.predict_tiles(retina.blocks, batch_size=batch_size)
        retina.preds = preds_squeezed

        # removes half of the overlap area on each side and stitches patches directly
        probability_map = self._stitch_predictions(
            preds_squeezed,
            retina.right_pad,
            retina.new_shape,
            retina.shape,
            retina.original_image.shape,
        )

        prediction = probability_map > threshold

        # based on the prediction mode, saves the results differently in the retina object
        if mode == "count":
            retina.probability_map = probability_map
            retina.prediction = prediction
        elif mode == "seg":
            retina.segmentation_probability_map = prediction
            retina.segmentation = prediction

        # Old skimage resize. Uses a lot of ram
        # retina.probability_map = resize(retina.probability_map, retina.original_image.shape)

        # applies the threshold                                                                                                  # MAKE IT CHANGABLE
        # retina.prediction = retina.probability_map > threshold

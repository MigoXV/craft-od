from hezar.models import Model
from hezar.utils import load_image, draw_boxes, show_image
import PIL
import imageio

# from hezar.models.text_detection.craft import CraftTextDetection

from craft_od.model.craft_text_detection import CraftTextDetection
from craft_od.model.craft_text_detection_config import CraftTextDetectionConfig
from omegaconf import OmegaConf

import torch




model = CraftTextDetection.from_pretrained("./model-bin/CRAFT", device="cuda")
image = load_image("data-bin/test01/test01.png")
outputs = model.predict(image)
result_image = draw_boxes(image, outputs[0]["boxes"])
# show_image(result_image, "text_detected")
# Save the result image
imageio.imwrite("data-bin/test01/test02_result.png", result_image)

# model = Model.load("./model-bin/CRAFT", device="cuda")
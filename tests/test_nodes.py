import io
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


NODES_PATH = Path(__file__).resolve().parents[1] / "nodes.py"
SPEC = importlib.util.spec_from_file_location("chatgpt_gw_nodes", NODES_PATH)
assert SPEC is not None and SPEC.loader is not None
nodes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nodes)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self.payload


class FakeBinaryResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return self.payload


def make_jpeg_bytes(width=5, height=3, color=(32, 64, 128)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def async_image_responses(image_bytes, task_id="imgtask_test", request_id="request_test"):
    image_url = f"https://img.lumuyi.com/images/{task_id}-0.jpg"
    return [
        FakeResponse(
            {
                "task_id": task_id,
                "request_id": request_id,
                "status": "processing",
            }
        ),
        FakeResponse(
            {
                "task_id": task_id,
                "request_id": request_id,
                "status": "completed",
                "result": {"data": [{"url": image_url}]},
            }
        ),
        FakeBinaryResponse(image_bytes),
    ]

class FakeVideo:
    def __init__(self, payload=b"source-mp4", duration=8.7):
        self.payload = payload
        self.duration = duration
        self.saved_format = None

    def get_duration(self):
        return self.duration

    def save_to(self, stream, format=None, **kwargs):
        self.saved_format = format
        stream.write(self.payload)


class PromptOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.ChatGPTPromptOptimizerGW()

    def test_success_and_request_shape(self):
        response = {"choices": [{"message": {"content": "优化后的提示词"}}]}

        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            result = self.node.optimize_prompt(
                "secret-key", " 简单提示 ", " 系统指令 ", "gpt-5.5"
            )

        self.assertEqual(result, ("优化后的提示词",))
        request = mocked.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, nodes.CHAT_COMPLETIONS_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(payload["model"], "gpt-5.5")
        self.assertEqual(payload["messages"][1]["content"], "简单提示")
        self.assertFalse(payload["stream"])

    def test_all_model_mappings(self):
        response = {"choices": [{"message": {"content": "result"}}]}
        for model_id in (
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5.5",
        ):
            with self.subTest(model_id=model_id):
                with patch(
                    "urllib.request.urlopen", return_value=FakeResponse(response)
                ) as mocked:
                    self.node.optimize_prompt("key", "prompt", "system", model_id)

                payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
                self.assertEqual(payload["model"], model_id)

    def test_list_content_response(self):
        response = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "part 1"},
                            {"type": "text", "text": "part 2"},
                        ]
                    }
                }
            ]
        }
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)):
            result = self.node.optimize_prompt("key", "prompt", "system", "gpt-5.5")
        self.assertEqual(result, ("part 1part 2",))

    def test_empty_key_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "API Key"):
                self.node.optimize_prompt(" ", "prompt", "system", "gpt-5.5")
        mocked.assert_not_called()

    def test_node_is_not_cached(self):
        self.assertNotEqual(self.node.IS_CHANGED(), self.node.IS_CHANGED())

    def test_http_error_message(self):
        error_body = io.BytesIO(
            json.dumps({"error": {"message": "invalid model"}}).encode("utf-8")
        )
        error = nodes.urllib.error.HTTPError(
            nodes.CHAT_COMPLETIONS_URL, 400, "Bad Request", {}, error_body
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "invalid model"):
                self.node.optimize_prompt("key", "prompt", "system", "gpt-5.5")


class GrokPromptOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokPromptOptimizerGW()

    def test_fixed_model_is_sent_and_text_is_returned(self):
        response = {"choices": [{"message": {"content": "Grok 优化结果"}}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            result = self.node.optimize_prompt(
                "secret-key",
                " 简单提示 ",
                " 系统要求 ",
            )

        self.assertEqual(result, ("Grok 优化结果",))
        request = mocked.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, nodes.CHAT_COMPLETIONS_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(payload["model"], "grok-4.5")
        self.assertEqual(payload["messages"][0]["content"], "系统要求")
        self.assertEqual(payload["messages"][1]["content"], "简单提示")
        self.assertFalse(payload["stream"])

    def test_model_is_fixed_and_not_exposed_as_input(self):
        required = self.node.INPUT_TYPES()["required"]
        self.assertEqual(self.node.MODEL, "grok-4.5")
        self.assertNotIn("model", required)
        self.assertEqual(
            set(required),
            {"api_key", "user_prompt", "system_prompt"},
        )

    def test_empty_prompt_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "用户输入"):
                self.node.optimize_prompt("key", " ", "system")
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokPromptOptimizerGW"],
            nodes.GrokPromptOptimizerGW,
        )
        self.assertIn(
            "Grok 提示词优化",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokPromptOptimizerGW"],
        )


class ImagePromptReverseTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.ChatGPTImagePromptReverseGW()
        self.image = np.zeros((1, 4, 6, 3), dtype=np.float32)
        self.image[:, :, :, 0] = 1.0

    def test_image_is_sent_and_response_is_returned(self):
        response = {"choices": [{"message": {"content": "反推后的图片提示词"}}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            result = self.node.reverse_prompt(
                self.image,
                "secret-key",
                "请反推提示词",
                "系统要求",
                "gpt-5.6-sol",
            )

        self.assertEqual(result, ("反推后的图片提示词",))
        payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["model"], "gpt-5.6-sol")
        content = payload["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "请反推提示词"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["detail"], "high")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        )

    def test_encoded_image_is_valid_jpeg(self):
        data_url = self.node._image_to_data_url(self.image)
        encoded = data_url.split(",", 1)[1]
        decoded = io.BytesIO(nodes.base64.b64decode(encoded))
        with Image.open(decoded) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (6, 4))

    def test_large_image_is_resized(self):
        image = np.zeros((1, 100, 3000, 3), dtype=np.float32)
        data_url = self.node._image_to_data_url(image)
        encoded = data_url.split(",", 1)[1]
        with Image.open(io.BytesIO(nodes.base64.b64decode(encoded))) as decoded:
            self.assertEqual(decoded.width, 2048)
            self.assertLess(decoded.height, 100)

    def test_invalid_image_shape_is_rejected(self):
        invalid = np.zeros((1, 8, 8), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "图片格式不正确"):
            self.node._image_to_data_url(invalid)


class GrokImagePromptReverseTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokImagePromptReverseGW()
        self.image = np.zeros((1, 5, 7, 3), dtype=np.float32)
        self.image[:, :, :, 2] = 1.0

    def test_fixed_model_image_request_and_text_output(self):
        response = {"choices": [{"message": {"content": "Grok 反推结果"}}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            result = self.node.reverse_prompt(
                self.image,
                "secret-key",
                " 反推这张图片 ",
                " 系统要求 ",
            )

        self.assertEqual(result, ("Grok 反推结果",))
        request = mocked.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, nodes.CHAT_COMPLETIONS_URL)
        self.assertEqual(payload["model"], "grok-4.5")
        self.assertEqual(payload["messages"][0]["content"], "系统要求")
        content = payload["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "反推这张图片"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["detail"], "high")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        )

    def test_model_is_fixed_and_not_exposed_as_input(self):
        required = self.node.INPUT_TYPES()["required"]
        self.assertEqual(self.node.MODEL, "grok-4.5")
        self.assertNotIn("model", required)
        self.assertEqual(
            set(required),
            {"image", "api_key", "reverse_instruction", "system_prompt"},
        )

    def test_empty_instruction_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "反推要求"):
                self.node.reverse_prompt(self.image, "key", " ", "system")
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokImagePromptReverseGW"],
            nodes.GrokImagePromptReverseGW,
        )
        self.assertIn(
            "Grok 图片反推提示词",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokImagePromptReverseGW"],
        )


class ImageGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.ChatGPTImageGeneratorGW()

    @staticmethod
    def make_png_base64(width=5, height=3):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), (32, 64, 128)).save(buffer, format="PNG")
        return nodes.base64.b64encode(buffer.getvalue()).decode("ascii")

    def test_fixed_model_request_and_comfy_image_output(self):
        responses = async_image_responses(make_jpeg_bytes())
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            result = self.node.generate_image(
                " 一只白猫 ", "secret-key", "auto", "high", "1"
            )

        submit_request = mocked.call_args_list[0].args[0]
        poll_request = mocked.call_args_list[1].args[0]
        download_request = mocked.call_args_list[2].args[0]
        payload = json.loads(submit_request.data.decode("utf-8"))
        self.assertEqual(submit_request.full_url, nodes.IMAGE_GENERATIONS_ASYNC_URL)
        self.assertEqual(payload["model"], "gpt-image-2")
        self.assertEqual(payload["prompt"], "一只白猫")
        self.assertEqual(payload["size"], "auto")
        self.assertEqual(payload["output_format"], "jpeg")
        self.assertNotIn("n", payload)
        self.assertNotIn("response_format", payload)
        self.assertEqual(
            poll_request.full_url,
            f"{nodes.IMAGE_TASKS_URL}/imgtask_test",
        )
        self.assertEqual(poll_request.method, "GET")
        self.assertEqual(poll_request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(
            download_request.full_url,
            "https://img.lumuyi.com/images/imgtask_test-0.jpg",
        )
        self.assertEqual(tuple(result[0].shape), (1, 3, 5, 3))
        self.assertGreater(float(result[0][0, 0, 0, 2]), 0.45)

    def test_requested_size_is_enforced_when_gateway_ignores_it(self):
        responses = async_image_responses(make_jpeg_bytes(16, 9))
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            result = self.node.generate_image(
                "square image",
                "key",
                "1K · 1:1 (1024x1024)",
                "medium",
                "1",
            )

        payload = json.loads(mocked.call_args_list[0].args[0].data.decode("utf-8"))
        self.assertEqual(payload["size"], "1024x1024")
        self.assertEqual(payload["prompt"], "square image\n\n1:1")
        self.assertEqual(payload["output_format"], "jpeg")
        self.assertEqual(tuple(result[0].shape), (1, 1024, 1024, 3))

    def test_auto_size_preserves_gateway_dimensions(self):
        payload = nodes.base64.b64decode(self.make_png_base64(17, 11))
        tensor = self.node._image_bytes_to_tensor(payload, None)
        self.assertEqual(tuple(tensor.shape), (1, 11, 17, 3))

    def test_invalid_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "无效的图片尺寸"):
            self.node._parse_target_size("bad")
        with self.assertRaisesRegex(ValueError, "1 到 3840"):
            self.node._parse_target_size("4096x4096")
        with self.assertRaisesRegex(ValueError, "总像素"):
            self.node._parse_target_size("1024x576")

    def test_all_fifteen_size_presets_are_valid(self):
        self.assertEqual(len(nodes.IMAGE_SIZE_PRESETS), 15)
        expected_groups = {
            "1K": {"16:9", "4:3", "1:1", "9:16", "3:4"},
            "2K": {"16:9", "4:3", "1:1", "9:16", "3:4"},
            "4K": {"16:9", "4:3", "1:1", "9:16", "3:4"},
        }
        for group, ratios in expected_groups.items():
            labels = [label for label in nodes.IMAGE_SIZE_PRESETS if label.startswith(group)]
            self.assertEqual(len(labels), 5)
            for ratio in ratios:
                self.assertTrue(any(f"· {ratio} " in label for label in labels))

        for size in nodes.IMAGE_SIZE_PRESETS.values():
            width, height = self.node._parse_target_size(size)
            self.assertEqual(width % 16, 0)
            self.assertEqual(height % 16, 0)
            self.assertLessEqual(width * height, 8_294_400)

    def test_model_is_not_exposed_as_an_input(self):
        required = self.node.INPUT_TYPES()["required"]
        self.assertNotIn("model", required)
        self.assertEqual(self.node.MODEL, "gpt-image-2")
        self.assertEqual(self.node.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(required["batch_count"][0], ["1", "2", "3", "4"])
        self.assertEqual(required["batch_count"][1]["default"], "1")

    def test_four_images_are_returned_as_comfy_batch(self):
        responses = []
        for index in range(4):
            responses.extend(
                async_image_responses(
                    make_jpeg_bytes(8, 6),
                    task_id=f"imgtask_batch_{index}",
                    request_id=f"request_batch_{index}",
                )
            )
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            result = self.node.generate_image(
                "four variants", "key", "auto", "low", "4"
            )

        self.assertEqual(mocked.call_count, 12)
        for index in range(4):
            submit_request = mocked.call_args_list[index * 3].args[0]
            payload = json.loads(submit_request.data.decode("utf-8"))
            self.assertEqual(submit_request.full_url, nodes.IMAGE_GENERATIONS_ASYNC_URL)
            self.assertEqual(payload["output_format"], "jpeg")
            self.assertNotIn("n", payload)
        self.assertEqual(tuple(result[0].shape), (4, 6, 8, 3))

    def test_missing_image_reports_request_index(self):
        responses = async_image_responses(
            make_jpeg_bytes(), task_id="imgtask_first", request_id="request_first"
        )
        responses.extend(
            [
                FakeResponse(
                    {
                        "task_id": "imgtask_second",
                        "request_id": "request_second",
                        "status": "processing",
                    }
                ),
                FakeResponse(
                    {
                        "task_id": "imgtask_second",
                        "request_id": "request_second",
                        "status": "completed",
                        "result": {"data": []},
                    }
                ),
            ]
        )
        with patch("urllib.request.urlopen", side_effect=responses), patch.object(
            nodes.time, "sleep", return_value=None
        ):
            with self.assertRaisesRegex(
                RuntimeError, "第 2/4 张图片生成失败.*completed without an image URL"
            ):
                self.node.generate_image("prompt", "key", "auto", "low", "4")

    def test_invalid_batch_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 到 4"):
            self.node.generate_image("prompt", "key", "auto", "low", "5")

    def test_responses_api_result_is_supported(self):
        response = {
            "output": [
                {
                    "type": "image_generation_call",
                    "result": self.make_png_base64(2, 4),
                }
            ]
        }
        image_payloads = self.node._extract_generated_image_payloads(response)
        tensor = self.node._image_bytes_to_tensor(image_payloads[0])
        self.assertEqual(tuple(tensor.shape), (1, 4, 2, 3))

    def test_missing_image_is_rejected(self):
        responses = [
            FakeResponse(
                {
                    "task_id": "imgtask_empty",
                    "request_id": "request_empty",
                    "status": "processing",
                }
            ),
            FakeResponse(
                {
                    "task_id": "imgtask_empty",
                    "request_id": "request_empty",
                    "status": "completed",
                    "result": {"data": []},
                }
            ),
        ]
        with patch("urllib.request.urlopen", side_effect=responses), patch.object(
            nodes.time, "sleep", return_value=None
        ):
            with self.assertRaisesRegex(
                RuntimeError, "completed without an image URL.*task_id=imgtask_empty"
            ):
                self.node.generate_image("prompt", "key", "auto", "auto", "1")


    def test_poll_network_error_retries_without_resubmitting_task(self):
        submission = {
            "task_id": "imgtask_retry",
            "request_id": "request_retry",
            "status": "processing",
        }
        completed = {
            "task_id": "imgtask_retry",
            "request_id": "request_retry",
            "status": "completed",
            "result": {
                "data": [
                    {
                        "url": "https://img.lumuyi.com/images/imgtask_retry-0.jpg"
                    }
                ]
            },
        }
        responses = [
            FakeResponse(submission),
            nodes.urllib.error.URLError("temporary disconnect"),
            FakeResponse(completed),
            FakeBinaryResponse(make_jpeg_bytes()),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            result = self.node.generate_image("retry", "key", "auto", "low", "1")

        submit_calls = [
            call
            for call in mocked.call_args_list
            if call.args[0].full_url == nodes.IMAGE_GENERATIONS_ASYNC_URL
        ]
        self.assertEqual(len(submit_calls), 1)
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(tuple(result[0].shape), (1, 3, 5, 3))

    def test_signed_temporary_result_url_is_rejected(self):
        response = {
            "status": "completed",
            "result": {
                "data": [
                    {
                        "url": (
                            "https://img.lumuyi.com/images/result.jpg"
                            "?X-Amz-Signature=abc&X-Amz-Expires=60"
                        )
                    }
                ]
            },
        }
        with self.assertRaisesRegex(RuntimeError, "signed temporary URL"):
            self.node._extract_async_image_urls(
                response, "imgtask_signed", "request_signed"
            )

    def test_result_url_must_use_permanent_image_host(self):
        response = {
            "status": "completed",
            "result": {
                "data": [{"url": "https://example.com/result.jpg"}]
            },
        }
        with self.assertRaisesRegex(RuntimeError, "img.lumuyi.com"):
            self.node._extract_async_image_urls(
                response, "imgtask_host", "request_host"
            )

    def test_poll_url_must_stay_on_configured_sub2api_host(self):
        submission = {
            "task_id": "imgtask_poll_host",
            "request_id": "request_poll_host",
            "status": "processing",
            "poll_url": "https://example.com/v1/images/tasks/imgtask_poll_host",
        }
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(RuntimeError, "configured Sub2API service"):
                self.node._wait_for_async_image_task(submission, "key")
        mocked.assert_not_called()


class GrokImageGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokImageGeneratorGW()

    @staticmethod
    def make_png_base64(width=6, height=4):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), (96, 48, 144)).save(
            buffer, format="PNG"
        )
        return nodes.base64.b64encode(buffer.getvalue()).decode("ascii")

    def test_model_dropdown_has_only_requested_models(self):
        model_input = self.node.INPUT_TYPES()["required"]["model"]
        self.assertEqual(
            model_input[0],
            [
                "grok-imagine-image",
                "grok-imagine-image-quality",
                "grok-imagine-image-pro",
            ],
        )
        self.assertEqual(model_input[1]["default"], "grok-imagine-image")

    def test_each_selected_model_is_sent_and_image_is_returned(self):
        response = {"data": [{"b64_json": self.make_png_base64()}]}
        for model in (
            "grok-imagine-image",
            "grok-imagine-image-quality",
            "grok-imagine-image-pro",
        ):
            with self.subTest(model=model):
                with patch(
                    "urllib.request.urlopen", return_value=FakeResponse(response)
                ) as mocked:
                    result = self.node.generate_image(
                        " 星空下的城市 ",
                        "secret-key",
                        "auto",
                        "high",
                        "1",
                        model,
                    )

                request = mocked.call_args.args[0]
                payload = json.loads(request.data.decode("utf-8"))
                self.assertEqual(request.full_url, nodes.IMAGE_GENERATIONS_URL)
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["prompt"], "星空下的城市")
                self.assertEqual(payload["response_format"], "b64_json")
                self.assertNotIn("n", payload)
                self.assertEqual(tuple(result[0].shape), (1, 4, 6, 3))

    def test_multiple_outputs_still_use_sequential_requests(self):
        response = {"data": [{"b64_json": self.make_png_base64()}]}
        with patch(
            "urllib.request.urlopen",
            side_effect=[FakeResponse(response) for _ in range(3)],
        ) as mocked:
            result = self.node.generate_image(
                "variants",
                "key",
                "auto",
                "medium",
                "3",
                "grok-imagine-image-quality",
            )

        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(tuple(result[0].shape), (3, 4, 6, 3))
        for call in mocked.call_args_list:
            payload = json.loads(call.args[0].data.decode("utf-8"))
            self.assertNotIn("n", payload)

    def test_url_result_is_downloaded_and_sent_to_comfy_output(self):
        image_bytes = nodes.base64.b64decode(self.make_png_base64(9, 5))
        response = {
            "data": [{"url": "https://images.example.test/result.png?token=secret"}]
        }
        with patch(
            "urllib.request.urlopen",
            side_effect=[FakeResponse(response), FakeBinaryResponse(image_bytes)],
        ) as mocked:
            result = self.node.generate_image(
                "prompt",
                "key",
                "auto",
                "high",
                "1",
                "grok-imagine-image",
            )

        self.assertEqual(mocked.call_count, 2)
        download_request = mocked.call_args_list[1].args[0]
        self.assertEqual(
            download_request.full_url,
            "https://images.example.test/result.png?token=secret",
        )
        self.assertIn("image/*", download_request.get_header("Accept"))
        self.assertEqual(download_request.get_header("Connection"), "close")
        self.assertEqual(tuple(result[0].shape), (1, 5, 9, 3))

    def test_url_download_retries_tls_style_connection_errors(self):
        image_bytes = nodes.base64.b64decode(self.make_png_base64())
        response = {"data": [{"url": "https://cdn.example.test/image.png"}]}
        tls_error = nodes.urllib.error.URLError("SSL unexpected EOF")
        with patch(
            "urllib.request.urlopen",
            side_effect=[
                FakeResponse(response),
                tls_error,
                tls_error,
                FakeBinaryResponse(image_bytes),
            ],
        ) as mocked, patch.object(nodes.time, "sleep") as sleep_mock:
            result = self.node.generate_image(
                "prompt",
                "key",
                "auto",
                "medium",
                "1",
                "grok-imagine-image-quality",
            )

        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(
            [call.args[0] for call in sleep_mock.call_args_list],
            [0.75, 1.5],
        )
        self.assertEqual(tuple(result[0].shape), (1, 4, 6, 3))

    def test_url_download_failure_reports_host_without_signed_query(self):
        error = nodes.urllib.error.URLError("SSL unexpected EOF")
        signed_url = "https://cdn.example.test/image.png?token=do-not-print"
        with patch("urllib.request.urlopen", side_effect=error), patch.object(
            nodes.time, "sleep"
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "cdn.example.test.*已尝试 3 次",
            ) as raised:
                self.node._download_generated_image_url(signed_url)

        self.assertNotIn("do-not-print", str(raised.exception))

    def test_unknown_model_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "不支持的 Grok 文生图模型"):
                self.node.generate_image(
                    "prompt", "key", "auto", "low", "1", "other-model"
                )
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokImageGeneratorGW"],
            nodes.GrokImageGeneratorGW,
        )
        self.assertIn(
            "Grok 文生图",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokImageGeneratorGW"],
        )


class ImageEditorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.ChatGPTImageEditorGW()
        self.image = np.zeros((1, 6, 8, 3), dtype=np.float32)
        self.image[:, :, :, 1] = 1.0

    @staticmethod
    def make_png_base64(width=7, height=5):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), (80, 120, 160)).save(
            buffer, format="PNG"
        )
        return nodes.base64.b64encode(buffer.getvalue()).decode("ascii")

    def test_one_required_image_and_three_optional_inputs(self):
        inputs = self.node.INPUT_TYPES()
        self.assertIn("image_1", inputs["required"])
        self.assertEqual(
            set(inputs["optional"]),
            {"image_2", "image_3", "image_4"},
        )
        self.assertEqual(self.node.MODEL, "gpt-image-2")
        self.assertNotIn("model", inputs["required"])
        self.assertNotIn("batch_count", inputs["required"])

    def test_one_image_edit_uses_multipart_and_returns_comfy_image(self):
        responses = async_image_responses(
            make_jpeg_bytes(7, 5, color=(80, 120, 160)),
            task_id="imgtask_edit",
            request_id="request_edit",
        )
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            result = self.node.edit_image(
                self.image,
                " 把背景改成夜晚 ",
                "secret-key",
                "auto",
                "high",
            )

        submit_request = mocked.call_args_list[0].args[0]
        poll_request = mocked.call_args_list[1].args[0]
        download_request = mocked.call_args_list[2].args[0]
        body = submit_request.data.decode("latin-1")
        separator = chr(13) + chr(10)
        self.assertEqual(submit_request.full_url, nodes.IMAGE_EDITS_ASYNC_URL)
        self.assertTrue(
            submit_request.get_header("Content-type").startswith(
                "multipart/form-data; boundary="
            )
        )
        self.assertEqual(
            submit_request.get_header("Authorization"), "Bearer secret-key"
        )
        self.assertIn('name="model"' + separator * 2 + "gpt-image-2", body)
        self.assertIn('name="output_format"' + separator * 2 + "jpeg", body)
        self.assertIn(
            b'name="prompt"' + bytes((13, 10, 13, 10)) + "把背景改成夜晚".encode("utf-8"),
            submit_request.data,
        )
        self.assertEqual(body.count('name="image[]"'), 1)
        self.assertEqual(
            poll_request.full_url,
            f"{nodes.IMAGE_TASKS_URL}/imgtask_edit",
        )
        self.assertEqual(poll_request.get_header("Authorization"), "Bearer secret-key")
        self.assertEqual(
            download_request.full_url,
            "https://img.lumuyi.com/images/imgtask_edit-0.jpg",
        )
        self.assertEqual(tuple(result[0].shape), (1, 5, 7, 3))

    def test_selected_ratio_is_appended_to_openai_edit_prompt(self):
        responses = async_image_responses(
            make_jpeg_bytes(16, 9, color=(80, 120, 160)),
            task_id="imgtask_edit_ratio",
        )
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            self.node.edit_image(
                self.image,
                "改成电影画面",
                "key",
                "1K · 16:9 (1280x720)",
                "high",
            )

        submit_request = mocked.call_args_list[0].args[0]
        body = submit_request.data
        expected = (
            b'name="prompt"'
            + bytes((13, 10, 13, 10))
            + "改成电影画面\n\n16:9".encode("utf-8")
        )
        self.assertIn(expected, body)

    def test_all_four_connected_images_are_uploaded(self):
        responses = async_image_responses(
            make_jpeg_bytes(7, 5, color=(80, 120, 160)),
            task_id="imgtask_four_refs",
        )
        images = [
            np.full((1, 3 + index, 4 + index, 3), index / 4, dtype=np.float32)
            for index in range(4)
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            self.node.edit_image(
                images[0],
                "combine",
                "key",
                "auto",
                "medium",
                image_2=images[1],
                image_3=images[2],
                image_4=images[3],
            )

        body = mocked.call_args_list[0].args[0].data.decode("latin-1")
        separator = chr(13) + chr(10)
        self.assertEqual(body.count('name="image[]"'), 4)
        self.assertIn('name="output_format"' + separator * 2 + "jpeg", body)
        for index in range(1, 5):
            self.assertIn(f'filename="reference_{index}.png"', body)

    def test_disconnected_optional_images_are_ignored(self):
        responses = async_image_responses(
            make_jpeg_bytes(7, 5, color=(80, 120, 160)),
            task_id="imgtask_single_ref",
        )
        with patch("urllib.request.urlopen", side_effect=responses) as mocked, patch.object(
            nodes.time, "sleep", return_value=None
        ):
            self.node.edit_image(
                self.image,
                "edit",
                "key",
                "auto",
                "auto",
                image_2=None,
                image_3=None,
                image_4=None,
            )

        body = mocked.call_args_list[0].args[0].data.decode("latin-1")
        self.assertEqual(body.count('name="image[]"'), 1)

    def test_each_connected_input_uses_first_batch_image(self):
        batch = np.zeros((2, 4, 5, 3), dtype=np.float32)
        batch[0, :, :, 0] = 1.0
        batch[1, :, :, 2] = 1.0
        payload = self.node._comfy_image_to_png_bytes(batch, 1)

        with Image.open(io.BytesIO(payload)) as image:
            self.assertEqual(image.size, (5, 4))
            self.assertGreater(image.getpixel((0, 0))[0], 250)
            self.assertLess(image.getpixel((0, 0))[2], 5)

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["ChatGPTImageEditorGW"],
            nodes.ChatGPTImageEditorGW,
        )
        self.assertIn("图片合成/修改", nodes.NODE_DISPLAY_NAME_MAPPINGS["ChatGPTImageEditorGW"])


class GrokImageEditorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokImageEditorGW()
        self.red = np.zeros((1, 4, 6, 3), dtype=np.float32)
        self.red[:, :, :, 0] = 1.0
        self.green = np.zeros((1, 5, 7, 3), dtype=np.float32)
        self.green[:, :, :, 1] = 1.0
        self.blue = np.zeros((1, 6, 8, 3), dtype=np.float32)
        self.blue[:, :, :, 2] = 1.0

    @staticmethod
    def make_png_base64(width=10, height=6):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), (40, 80, 120)).save(
            buffer, format="PNG"
        )
        return nodes.base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def data_url_first_pixel(data_url):
        encoded = data_url.split(",", 1)[1]
        with Image.open(io.BytesIO(nodes.base64.b64decode(encoded))) as image:
            return image.convert("RGB").getpixel((0, 0))

    def test_all_three_image_inputs_are_optional(self):
        inputs = self.node.INPUT_TYPES()
        self.assertFalse(any(name.startswith("image_") for name in inputs["required"]))
        self.assertEqual(
            set(inputs["optional"]),
            {"image_1", "image_2", "image_3"},
        )
        self.assertEqual(
            inputs["required"]["model"][0],
            [
                "grok-imagine-image",
                "grok-imagine-image-quality",
                "grok-imagine-image-pro",
            ],
        )
        self.assertEqual(
            inputs["required"]["model"][1]["default"],
            "grok-imagine-image-quality",
        )
        self.assertEqual(inputs["required"]["resolution"][0], ["1k", "2k"])

    def test_only_second_image_can_be_used_and_single_format_is_official_json(self):
        response = {"data": [{"b64_json": self.make_png_base64()}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            result = self.node.edit_image(
                " 修改背景 ",
                "secret-key",
                "grok-imagine-image-quality",
                "16:9",
                "2k",
                image_1=None,
                image_2=self.green,
                image_3=None,
            )

        request = mocked.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, nodes.IMAGE_EDITS_URL)
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(payload["model"], "grok-imagine-image-quality")
        self.assertEqual(payload["prompt"], "修改背景")
        self.assertEqual(payload["resolution"], "2k")
        self.assertEqual(payload["response_format"], "b64_json")
        self.assertIn("image", payload)
        self.assertNotIn("images", payload)
        self.assertNotIn("aspect_ratio", payload)
        self.assertTrue(payload["image"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(tuple(result[0].shape), (1, 6, 10, 3))

    def test_three_images_use_images_array_and_aspect_ratio(self):
        response = {"data": [{"b64_json": self.make_png_base64()}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            self.node.edit_image(
                "combine",
                "key",
                "grok-imagine-image-pro",
                "3:2",
                "1k",
                image_1=self.red,
                image_2=self.green,
                image_3=self.blue,
            )

        payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["model"], "grok-imagine-image-pro")
        self.assertNotIn("image", payload)
        self.assertEqual(len(payload["images"]), 3)
        self.assertEqual(payload["aspect_ratio"], "3:2")
        pixels = [self.data_url_first_pixel(item["url"]) for item in payload["images"]]
        self.assertEqual(pixels, [(255, 0, 0), (0, 255, 0), (0, 0, 255)])

    def test_non_contiguous_connected_images_are_collected(self):
        response = {"data": [{"b64_json": self.make_png_base64()}]}
        with patch("urllib.request.urlopen", return_value=FakeResponse(response)) as mocked:
            self.node.edit_image(
                "combine",
                "key",
                "grok-imagine-image-quality",
                "auto",
                "1k",
                image_1=self.red,
                image_2=None,
                image_3=self.blue,
            )

        payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(len(payload["images"]), 2)
        self.assertNotIn("aspect_ratio", payload)

    def test_all_images_disabled_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "不能全部屏蔽"):
                self.node.edit_image(
                    "edit",
                    "key",
                    "grok-imagine-image-quality",
                    "auto",
                    "1k",
                )
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokImageEditorGW"],
            nodes.GrokImageEditorGW,
        )
        self.assertIn(
            "Grok 图片合成/修改",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokImageEditorGW"],
        )


class GrokVideoGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokVideoGeneratorGW()
        self.image = np.zeros((1, 6, 8, 3), dtype=np.float32)
        self.image[:, :, :, 1] = 1.0

    def test_inputs_models_duration_slider_and_optional_image(self):
        inputs = self.node.INPUT_TYPES()
        self.assertEqual(
            inputs["required"]["model"][0],
            ["grok-imagine-video", "grok-imagine-video-1.5"],
        )
        duration = inputs["required"]["duration"][1]
        self.assertEqual(
            inputs["required"]["resolution"][0],
            ["480p", "720p", "1080p"],
        )
        self.assertEqual(duration["min"], 1)
        self.assertEqual(duration["max"], 15)
        self.assertEqual(duration["display"], "slider")
        self.assertEqual(set(inputs["optional"]), {"image"})
        self.assertEqual(self.node.RETURN_TYPES, ("VIDEO",))

    def test_text_to_video_submits_polls_and_returns_native_video(self):
        responses = [
            FakeResponse({"request_id": "task-123"}),
            FakeResponse(
                {
                    "status": "done",
                    "progress": 100,
                    "video": {"url": "/v1/videos/task-123/content"},
                }
            ),
            FakeBinaryResponse(b"fake-mp4-video"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            result = self.node.generate_video(
                " cinematic camera move ",
                "secret-key",
                "grok-imagine-video",
                "720p",
                "auto",
                15,
            )

        create_request = mocked.call_args_list[0].args[0]
        create_payload = json.loads(create_request.data.decode("utf-8"))
        self.assertEqual(create_request.full_url, nodes.VIDEO_GENERATIONS_URL)
        self.assertEqual(create_payload["model"], "grok-imagine-video")
        self.assertEqual(create_payload["prompt"], "cinematic camera move")
        self.assertEqual(create_payload["duration"], 15)
        self.assertEqual(create_payload["resolution"], "720p")
        self.assertNotIn("aspect_ratio", create_payload)
        self.assertNotIn("image", create_payload)

        poll_request = mocked.call_args_list[1].args[0]
        self.assertEqual(
            poll_request.full_url,
            f"{nodes.API_BASE_URL}/v1/videos/task-123",
        )
        self.assertEqual(poll_request.method, "GET")
        self.assertEqual(poll_request.get_header("Authorization"), "Bearer secret-key")
        content_request = mocked.call_args_list[2].args[0]
        self.assertEqual(
            content_request.full_url,
            f"{nodes.API_BASE_URL}/v1/videos/task-123/content",
        )
        self.assertEqual(
            content_request.get_header("Authorization"), "Bearer secret-key"
        )
        video_source = result[0].get_stream_source()
        self.assertEqual(video_source.read(), b"fake-mp4-video")

    def test_image_to_video_uses_base64_data_uri_and_15_model(self):
        responses = [
            FakeResponse({"request_id": "image-task"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {"url": "/v1/videos/image-task/content"},
                }
            ),
            FakeBinaryResponse(b"image-to-video"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            self.node.generate_video(
                "animate the scene",
                "key",
                "grok-imagine-video-1.5",
                "1080p",
                "9:16",
                12,
                image=self.image,
            )

        payload = json.loads(mocked.call_args_list[0].args[0].data.decode("utf-8"))
        self.assertEqual(payload["model"], "grok-imagine-video-1.5")
        self.assertEqual(payload["resolution"], "1080p")
        self.assertEqual(payload["aspect_ratio"], "9:16")
        self.assertEqual(payload["duration"], 12)
        self.assertTrue(
            payload["image"]["image_url"].startswith("data:image/png;base64,")
        )

    def test_system_curl_is_used_when_python_tls_download_fails(self):
        responses = [
            FakeResponse({"request_id": "task-curl"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {"url": "/v1/videos/task-curl/content"},
                }
            ),
            nodes.urllib.error.URLError("TLS EOF"),
            nodes.urllib.error.URLError("TLS EOF"),
            nodes.urllib.error.URLError("TLS EOF"),
        ]
        curl_result = nodes.subprocess.CompletedProcess(
            args=[], returncode=0, stdout=b"curl-mp4", stderr=b""
        )
        with (
            patch("urllib.request.urlopen", side_effect=responses),
            patch.object(nodes.time, "sleep"),
            patch.object(nodes.subprocess, "run", return_value=curl_result) as curl,
        ):
            result = self.node.generate_video(
                "prompt",
                "key",
                "grok-imagine-video",
                "720p",
                "16:9",
                6,
            )

        command = curl.call_args.args[0]
        self.assertEqual(
            command[-1],
            f"{nodes.API_BASE_URL}/v1/videos/task-curl/content",
        )
        self.assertIn("Authorization: Bearer key", command)
        self.assertEqual(result[0].get_stream_source().read(), b"curl-mp4")

    def test_video_content_url_escapes_request_id(self):
        self.assertEqual(
            self.node._video_content_url("task /?#"),
            f"{nodes.API_BASE_URL}/v1/videos/task%20%2F%3F%23/content",
        )

    def test_relative_content_url_is_accepted_only_for_same_task(self):
        response = {
            "video": {"url": "/v1/videos/task%20id/content"}
        }
        self.assertEqual(
            self.node._extract_video_url(response, "task id"),
            f"{nodes.API_BASE_URL}/v1/videos/task%20id/content",
        )
        self.assertEqual(self.node._extract_video_url(response, "other-task"), "")
        self.assertEqual(
            self.node._extract_video_url(
                {"video": {"url": "/downloads/video.mp4"}}, "task id"
            ),
            "",
        )

    def test_absolute_legacy_video_url_remains_compatible(self):
        original = (
            "https://vidgen.x.ai/xai-vidgen-bucket/video%20name.mp4"
            "?Expires=123&Signature=a%2Fb%2Bc&Key-Pair-Id=key"
        )
        self.assertEqual(
            self.node._extract_video_url({"video": {"url": original}}, "task"),
            original,
        )

    def test_15_model_without_image_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "只支持图生视频"):
                self.node.generate_video(
                    "prompt",
                    "key",
                    "grok-imagine-video-1.5",
                    "720p",
                    "16:9",
                    6,
                )
        mocked.assert_not_called()

    def test_duration_over_15_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "1 到 15"):
                self.node.generate_video(
                    "prompt",
                    "key",
                    "grok-imagine-video",
                    "720p",
                    "16:9",
                    16,
                )
        mocked.assert_not_called()

    def test_1080p_is_rejected_for_original_model_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "1080p"):
                self.node.generate_video(
                    "prompt",
                    "key",
                    "grok-imagine-video",
                    "1080p",
                    "16:9",
                    6,
                )
        mocked.assert_not_called()

    def test_failed_poll_result_is_reported(self):
        responses = [
            FakeResponse({"request_id": "task-failed"}),
            FakeResponse({"status": "failed", "error": {"message": "blocked"}}),
        ]
        with patch("urllib.request.urlopen", side_effect=responses):
            with self.assertRaisesRegex(RuntimeError, "blocked"):
                self.node.generate_video(
                    "prompt",
                    "key",
                    "grok-imagine-video",
                    "720p",
                    "16:9",
                    6,
                )

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokVideoGeneratorGW"],
            nodes.GrokVideoGeneratorGW,
        )
        self.assertIn(
            "Grok 视频",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokVideoGeneratorGW"],
        )


class GrokReferenceVideoGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokReferenceVideoGeneratorGW()
        self.image_1 = np.zeros((1, 6, 8, 3), dtype=np.float32)
        self.image_1[:, :, :, 0] = 1.0
        self.image_2 = np.zeros((1, 5, 7, 3), dtype=np.float32)
        self.image_2[:, :, :, 1] = 1.0
        self.image_3 = np.zeros((1, 4, 6, 3), dtype=np.float32)
        self.image_3[:, :, :, 2] = 1.0

    def test_inputs_fixed_model_seven_optional_images_and_ten_second_slider(self):
        inputs = self.node.INPUT_TYPES()
        self.assertNotIn("model", inputs["required"])
        self.assertEqual(
            inputs["required"]["resolution"][0],
            ["480p", "720p"],
        )
        duration = inputs["required"]["duration"][1]
        self.assertEqual(duration["default"], 10)
        self.assertEqual(duration["max"], 10)
        self.assertEqual(duration["display"], "slider")
        self.assertEqual(
            set(inputs["optional"]),
            {
                "reference_0",
                "reference_1",
                "reference_2",
                "reference_3",
                "reference_4",
                "reference_5",
                "reference_6",
            },
        )
        self.assertEqual(self.node.RETURN_TYPES, ("VIDEO",))

    def test_non_contiguous_references_use_official_payload_and_content_proxy(self):
        responses = [
            FakeResponse({"request_id": "reference-task"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {
                        "url": "/v1/videos/reference-task/content"
                    },
                }
            ),
            FakeBinaryResponse(b"reference-video"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            result = self.node.generate_reference_video(
                " use the person and the product ",
                "secret-key",
                "720p",
                "16:9",
                10,
                reference_0=self.image_1,
                reference_2=self.image_3,
            )

        create_request = mocked.call_args_list[0].args[0]
        payload = json.loads(create_request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "grok-imagine-video")
        self.assertEqual(payload["prompt"], "use the person and the product")
        self.assertEqual(payload["duration"], 10)
        self.assertEqual(payload["resolution"], "720p")
        self.assertEqual(payload["aspect_ratio"], "16:9")
        self.assertEqual(len(payload["reference_images"]), 2)
        for reference in payload["reference_images"]:
            self.assertEqual(set(reference), {"url"})
            self.assertTrue(reference["url"].startswith("data:image/png;base64,"))

        download_request = mocked.call_args_list[2].args[0]
        self.assertEqual(
            download_request.full_url,
            f"{nodes.API_BASE_URL}/v1/videos/reference-task/content",
        )
        self.assertEqual(
            result[0].get_stream_source().read(),
            b"reference-video",
        )

    def test_all_seven_references_are_sent(self):
        responses = [
            FakeResponse({"request_id": "three-reference-task"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {"url": "/v1/videos/three-reference-task/content"},
                }
            ),
            FakeBinaryResponse(b"three-reference-video"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            self.node.generate_reference_video(
                "prompt",
                "key",
                "480p",
                "auto",
                6,
                reference_0=self.image_1,
                reference_1=self.image_2,
                reference_2=self.image_3,
                reference_3=self.image_1,
                reference_4=self.image_2,
                reference_5=self.image_3,
                reference_6=self.image_1,
            )

        payload = json.loads(mocked.call_args_list[0].args[0].data.decode("utf-8"))
        self.assertEqual(len(payload["reference_images"]), 7)
        self.assertNotIn("aspect_ratio", payload)

    def test_missing_reference_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "至少连接一张参考图"):
                self.node.generate_reference_video(
                    "prompt",
                    "key",
                    "720p",
                    "16:9",
                    10,
                )
        mocked.assert_not_called()

    def test_duration_over_ten_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "1 到 10 秒"):
                self.node.generate_reference_video(
                    "prompt",
                    "key",
                    "720p",
                    "16:9",
                    11,
                    reference_0=self.image_1,
                )
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokReferenceVideoGeneratorGW"],
            nodes.GrokReferenceVideoGeneratorGW,
        )
        self.assertIn(
            "Grok 参考图生视频",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokReferenceVideoGeneratorGW"],
        )


class GrokVideoEditorTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokVideoEditorGW()

    def test_inputs_use_required_video_and_fixed_model(self):
        inputs = self.node.INPUT_TYPES()
        self.assertEqual(
            set(inputs["required"]),
            {"video", "prompt", "api_key"},
        )
        self.assertNotIn("model", inputs["required"])
        self.assertEqual(self.node.MODEL, "grok-imagine-video")
        self.assertEqual(self.node.RETURN_TYPES, ("VIDEO",))

    def test_video_is_uploaded_to_official_edit_endpoint_and_result_is_returned(self):
        source_video = FakeVideo(b"input-mp4", 8.7)
        responses = [
            FakeResponse({"request_id": "edit-task"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {"url": "/v1/videos/edit-task/content"},
                }
            ),
            FakeBinaryResponse(b"edited-mp4"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            result = self.node.edit_video(
                source_video,
                " add a silver necklace ",
                "secret-key",
            )

        create_request = mocked.call_args_list[0].args[0]
        payload = json.loads(create_request.data.decode("utf-8"))
        self.assertEqual(create_request.full_url, nodes.VIDEO_EDITS_URL)
        self.assertEqual(payload["model"], "grok-imagine-video")
        self.assertEqual(payload["prompt"], "add a silver necklace")
        self.assertEqual(
            set(payload),
            {"model", "prompt", "video"},
        )
        data_uri = payload["video"]["url"]
        self.assertTrue(data_uri.startswith("data:video/mp4;base64,"))
        self.assertEqual(
            nodes.base64.b64decode(data_uri.split(",", 1)[1]),
            b"input-mp4",
        )
        self.assertEqual(
            source_video.saved_format,
            nodes.Types.VideoContainer.MP4,
        )

        download_request = mocked.call_args_list[2].args[0]
        self.assertEqual(
            download_request.full_url,
            f"{nodes.API_BASE_URL}/v1/videos/edit-task/content",
        )
        self.assertEqual(
            result[0].get_stream_source().read(),
            b"edited-mp4",
        )

    def test_video_over_official_duration_limit_is_rejected_before_request(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "8.7 秒"):
                self.node.edit_video(
                    FakeVideo(duration=8.71),
                    "edit",
                    "key",
                )
        mocked.assert_not_called()

    def test_empty_prompt_is_rejected_before_video_encoding(self):
        source_video = FakeVideo()
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "提示词不能为空"):
                self.node.edit_video(source_video, " ", "key")
        self.assertIsNone(source_video.saved_format)
        mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokVideoEditorGW"],
            nodes.GrokVideoEditorGW,
        )
        self.assertIn(
            "Grok 视频编辑",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokVideoEditorGW"],
        )


class GrokVideoExtensionTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.GrokVideoExtensionGW()

    def test_inputs_use_fixed_model_and_official_duration_slider(self):
        inputs = self.node.INPUT_TYPES()
        self.assertEqual(
            set(inputs["required"]),
            {"video", "prompt", "api_key", "duration"},
        )
        self.assertNotIn("model", inputs["required"])
        self.assertEqual(self.node.MODEL, "grok-imagine-video")
        duration = inputs["required"]["duration"][1]
        self.assertEqual(duration["default"], 6)
        self.assertEqual(duration["min"], 2)
        self.assertEqual(duration["max"], 10)
        self.assertEqual(duration["display"], "slider")
        self.assertEqual(self.node.RETURN_TYPES, ("VIDEO",))

    def test_video_is_uploaded_to_extension_endpoint_and_result_is_returned(self):
        source_video = FakeVideo(b"source-extension-mp4", 7.0)
        responses = [
            FakeResponse({"request_id": "extension-task"}),
            FakeResponse(
                {
                    "status": "done",
                    "video": {"url": "/v1/videos/extension-task/content"},
                }
            ),
            FakeBinaryResponse(b"extended-result-mp4"),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as mocked:
            result = self.node.extend_video(
                source_video,
                " continue into deep space ",
                "secret-key",
                10,
            )

        create_request = mocked.call_args_list[0].args[0]
        payload = json.loads(create_request.data.decode("utf-8"))
        self.assertEqual(create_request.full_url, nodes.VIDEO_EXTENSIONS_URL)
        self.assertEqual(payload["model"], "grok-imagine-video")
        self.assertEqual(payload["prompt"], "continue into deep space")
        self.assertEqual(payload["duration"], 10)
        self.assertEqual(
            set(payload),
            {"model", "prompt", "duration", "video"},
        )
        data_uri = payload["video"]["url"]
        self.assertTrue(data_uri.startswith("data:video/mp4;base64,"))
        self.assertEqual(
            nodes.base64.b64decode(data_uri.split(",", 1)[1]),
            b"source-extension-mp4",
        )
        self.assertEqual(
            source_video.saved_format,
            nodes.Types.VideoContainer.MP4,
        )

        download_request = mocked.call_args_list[2].args[0]
        self.assertEqual(
            download_request.full_url,
            f"{nodes.API_BASE_URL}/v1/videos/extension-task/content",
        )
        self.assertEqual(
            result[0].get_stream_source().read(),
            b"extended-result-mp4",
        )

    def test_source_video_must_be_between_two_and_fifteen_seconds(self):
        with patch("urllib.request.urlopen") as mocked:
            with self.assertRaisesRegex(ValueError, "至少 2 秒"):
                self.node.extend_video(
                    FakeVideo(duration=1.9),
                    "continue",
                    "key",
                    6,
                )
            with self.assertRaisesRegex(ValueError, "最多接受 15 秒"):
                self.node.extend_video(
                    FakeVideo(duration=15.1),
                    "continue",
                    "key",
                    6,
                )
        mocked.assert_not_called()

    def test_extension_duration_must_be_between_two_and_ten_seconds(self):
        for duration in (1, 11):
            source_video = FakeVideo(duration=5.0)
            with self.subTest(duration=duration):
                with patch("urllib.request.urlopen") as mocked:
                    with self.assertRaisesRegex(ValueError, "2 到 10"):
                        self.node.extend_video(
                            source_video,
                            "continue",
                            "key",
                            duration,
                        )
                self.assertIsNone(source_video.saved_format)
                mocked.assert_not_called()

    def test_node_is_registered(self):
        self.assertIs(
            nodes.NODE_CLASS_MAPPINGS["GrokVideoExtensionGW"],
            nodes.GrokVideoExtensionGW,
        )
        self.assertIn(
            "Grok 视频扩展",
            nodes.NODE_DISPLAY_NAME_MAPPINGS["GrokVideoExtensionGW"],
        )


if __name__ == "__main__":
    unittest.main()

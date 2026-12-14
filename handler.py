import runpod
import os
import websocket
import base64
import json
import uuid
import logging
import urllib.request
import urllib.parse
import binascii  # Base64 에러 처리를 위해 import
import subprocess
import librosa
import shutil
import time

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def truncate_base64_for_log(base64_str, max_length=50):
    """Base64 문자열을 로깅용으로 앞부분만 잘라서 반환"""
    if not base64_str:
        return "None"
    if len(base64_str) <= max_length:
        return base64_str
    return f"{base64_str[:max_length]}... (총 {len(base64_str)} 문자)"


server_address = os.getenv("SERVER_ADDRESS", "127.0.0.1")
client_id = str(uuid.uuid4())
COMFY_INPUT_DIR = os.getenv("COMFY_INPUT_DIR", "/ComfyUI/input")


def comfy_input_name(path):
    """Return path relative to COMFY_INPUT_DIR so ComfyUI LoadImage/LoadAudio validation passes."""
    abs_path = os.path.abspath(path)
    abs_dir = os.path.abspath(COMFY_INPUT_DIR)
    if abs_path.startswith(abs_dir + os.sep):
        return os.path.relpath(abs_path, abs_dir)
    return path


def download_file_from_url(url, output_path):
    """URL에서 파일을 다운로드하는 함수"""
    try:
        # wget을 사용하여 파일 다운로드
        result = subprocess.run(
            ["wget", "-O", output_path, "--no-verbose", "--timeout=30", url],
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode == 0:
            logger.info(
                f"✅ URL에서 파일을 성공적으로 다운로드했습니다: {url} -> {output_path}"
            )
            return output_path
        else:
            logger.error(f"❌ wget 다운로드 실패: {result.stderr}")
            raise Exception(f"URL 다운로드 실패: {result.stderr}")
    except subprocess.TimeoutExpired:
        logger.error("❌ 다운로드 시간 초과")
        raise Exception("다운로드 시간 초과")
    except Exception as e:
        logger.error(f"❌ 다운로드 중 오류 발생: {e}")
        raise Exception(f"다운로드 중 오류 발생: {e}")


def save_base64_to_file(base64_data, temp_dir, output_filename):
    """Base64 데이터를 파일로 저장하는 함수"""
    try:
        # Base64 문자열 디코딩
        decoded_data = base64.b64decode(base64_data)

        # 디렉토리가 존재하지 않으면 생성
        os.makedirs(temp_dir, exist_ok=True)

        # 파일로 저장
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        with open(file_path, "wb") as f:
            f.write(decoded_data)

        logger.info(f"✅ Base64 입력을 '{file_path}' 파일로 저장했습니다.")
        return file_path
    except (binascii.Error, ValueError) as e:
        logger.error(f"❌ Base64 디코딩 실패: {e}")
        raise Exception(f"Base64 디코딩 실패: {e}")


def process_input(input_data, temp_dir, output_filename, input_type):
    """입력 데이터를 ComfyUI input 디렉토리에 스테이징하고 전체 파일 경로를 반환"""
    os.makedirs(COMFY_INPUT_DIR, exist_ok=True)
    staged_name = f"{temp_dir}_{output_filename}"
    staged_path = os.path.abspath(os.path.join(COMFY_INPUT_DIR, staged_name))

    if input_type == "path":
        logger.info(f"📁 경로 입력 처리: {input_data}")
        abs_in = os.path.abspath(input_data)
        abs_dir = os.path.abspath(COMFY_INPUT_DIR)
        if abs_in.startswith(abs_dir + os.sep):
            return abs_in
        if os.path.exists(input_data):
            shutil.copy2(input_data, staged_path)
            logger.info(f"✅ 경로 입력을 ComfyUI input으로 복사: {input_data} -> {staged_path}")
            return staged_path
        return input_data
    elif input_type == "url":
        logger.info(f"🌐 URL 입력 처리: {input_data}")
        return download_file_from_url(input_data, staged_path)
    elif input_type == "base64":
        logger.info(f"🔢 Base64 입력 처리")
        return save_base64_to_file(input_data, COMFY_INPUT_DIR, staged_name)
    else:
        raise Exception(f"지원하지 않는 입력 타입: {input_type}")


def queue_prompt(prompt, input_type="image", person_count="single"):
    url = f"http://{server_address}:8188/prompt"
    logger.info(f"Queueing prompt to: {url}")
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode("utf-8")

    # 디버깅을 위해 워크플로우 내용 로깅
    logger.info(f"워크플로우 노드 수: {len(prompt)}")
    if input_type == "image":
        logger.info(
            f"이미지 노드(284) 설정: {prompt.get('284', {}).get('inputs', {}).get('image', 'NOT_FOUND')}"
        )
    else:
        logger.info(
            f"비디오 노드(228) 설정: {prompt.get('228', {}).get('inputs', {}).get('video', 'NOT_FOUND')}"
        )
    logger.info(
        f"오디오 노드(125) 설정: {prompt.get('125', {}).get('inputs', {}).get('audio', 'NOT_FOUND')}"
    )
    logger.info(
        f"텍스트 노드(241) 설정: {prompt.get('241', {}).get('inputs', {}).get('positive_prompt', 'NOT_FOUND')}"
    )
    if person_count == "multi":
        if "307" in prompt:
            logger.info(
                f"두 번째 오디오 노드(307) 설정: {prompt.get('307', {}).get('inputs', {}).get('audio', 'NOT_FOUND')}"
            )
        elif "313" in prompt:
            logger.info(
                f"두 번째 오디오 노드(313) 설정: {prompt.get('313', {}).get('inputs', {}).get('audio', 'NOT_FOUND')}"
            )

    req = urllib.request.Request(url, data=data)
    req.add_header("Content-Type", "application/json")

    try:
        response = urllib.request.urlopen(req)
        result = json.loads(response.read())
        logger.info(f"프롬프트 전송 성공: {result}")
        return result
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        logger.error(f"HTTP 에러 발생: {e.code} - {e.reason}")
        logger.error(f"응답 내용: {err_body}")
        raise RuntimeError(f"ComfyUI HTTP {e.code} {e.reason}: {err_body}") from None
    except Exception as e:
        logger.error(f"프롬프트 전송 중 오류: {e}")
        raise


def get_image(filename, subfolder, folder_type):
    url = f"http://{server_address}:8188/view"
    logger.info(f"Getting image from: {url}")
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"{url}?{url_values}") as response:
        return response.read()


def get_history(prompt_id):
    url = f"http://{server_address}:8188/history/{prompt_id}"
    logger.info(f"Getting history from: {url}")
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())


def get_videos(ws, prompt, input_type="image", person_count="single"):
    prompt_id = queue_prompt(prompt, input_type, person_count)["prompt_id"]
    logger.info(f"워크플로우 실행 시작: prompt_id={prompt_id}")

    output_videos = {}
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message["type"] == "execution_error":
                err = message.get("data", {})
                if err.get("prompt_id") == prompt_id:
                    raise RuntimeError(
                        f"ComfyUI node {err.get('node_id')} ({err.get('node_type')}) error: "
                        f"{err.get('exception_type')}: {err.get('exception_message')}"
                    )
            if message["type"] == "executing":
                data = message["data"]
                if data["node"] is not None:
                    logger.info(f"노드 실행 중: {data['node']}")
                if data["node"] is None and data["prompt_id"] == prompt_id:
                    logger.info("워크플로우 실행 완료")
                    break
        else:
            continue

    logger.info(f"히스토리 조회 중: prompt_id={prompt_id}")
    history = get_history(prompt_id)[prompt_id]
    logger.info(f"출력 노드 수: {len(history['outputs'])}")

    for node_id in history["outputs"]:
        node_output = history["outputs"][node_id]
        videos_output = []
        media_items = list(node_output.get("gifs", [])) + list(node_output.get("videos", []))
        if media_items:
            logger.info(
                f"노드 {node_id}에서 {len(media_items)}개의 비디오 발견"
            )
            for idx, video in enumerate(media_items):
                # fullpath를 그대로 반환 (base64 인코딩하지 않음)
                video_path = video["fullpath"]
                logger.info(f"비디오 파일 경로: {video_path}")

                # 파일 존재 여부 및 크기 확인
                if os.path.exists(video_path):
                    file_size = os.path.getsize(video_path)
                    logger.info(
                        f"비디오 {idx+1} 발견: {video_path} (크기: {file_size} bytes)"
                    )
                else:
                    logger.warning(f"비디오 파일이 존재하지 않습니다: {video_path}")

                videos_output.append(video_path)
        else:
            logger.info(f"노드 {node_id}에 비디오 출력 없음")
        output_videos[node_id] = videos_output

    logger.info(f"총 {len(output_videos)}개 노드에서 비디오 파일 경로 수집 완료")
    return output_videos


def load_workflow(workflow_path):
    with open(workflow_path, "r") as file:
        return json.load(file)


def get_workflow_path(input_type, person_count):
    """input_type과 person_count에 따라 적절한 워크플로우 파일 경로를 반환"""
    if input_type == "image":
        if person_count == "single":
            return "/I2V_single.json"
        else:  # multi
            return "/I2V_multi.json"
    else:  # video
        if person_count == "single":
            return "/V2V_single.json"
        else:  # multi
            return "/V2V_multi.json"


def get_audio_duration(audio_path):
    """오디오 파일의 길이(초)를 반환"""
    try:
        duration = librosa.get_duration(path=audio_path)
        return duration
    except Exception as e:
        logger.warning(f"오디오 길이 계산 실패 ({audio_path}): {e}")
        return None


def calculate_max_frames_from_audio(wav_path, wav_path_2=None, fps=25, audio_type="para"):
    """오디오 길이를 기반으로 max_frames를 계산 (clamp 81..1500)"""
    durations = []

    duration1 = get_audio_duration(wav_path)
    if duration1 is not None:
        durations.append(duration1)
        logger.info(f"첫 번째 오디오 길이: {duration1:.2f}초")

    if wav_path_2:
        duration2 = get_audio_duration(wav_path_2)
        if duration2 is not None:
            durations.append(duration2)
            logger.info(f"두 번째 오디오 길이: {duration2:.2f}초")

    if not durations:
        logger.warning("오디오 길이를 계산할 수 없습니다. 기본값 81을 사용합니다.")
        return 81

    total_duration = sum(durations) if (wav_path_2 and audio_type == "add") else max(durations)
    required_frames = int(total_duration * fps) + 81
    if required_frames > 1500:
        raise ValueError(f"Audio requires {required_frames} frames ({total_duration:.2f}s); max supported is 1500")
    max_frames = max(81, required_frames)

    logger.info(
        f"오디오 길이 ({audio_type}): {total_duration:.2f}초, 계산된 max_frames: {max_frames}"
    )
    return max_frames



ALLOWED_SCHEDULERS = ("dpm++_sde", "euler", "unipc", "lcm")


def get_gpu_system_stats():
    """Fetch lightweight GPU name/VRAM telemetry from ComfyUI /system_stats (best-effort)."""
    try:
        url = f"http://{server_address}:8188/system_stats"
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read())
        devs = data.get("devices") or []
        if devs and isinstance(devs[0], dict):
            d0 = devs[0]
            return {
                "gpu_name": d0.get("name"),
                "vram_total_mb": round(d0.get("vram_total", 0) / (1024 * 1024)) if d0.get("vram_total") else None,
                "vram_free_mb": round(d0.get("vram_free", 0) / (1024 * 1024)) if d0.get("vram_free") else None,
            }
    except Exception:
        pass
    return {}


def apply_v7_optimizations(prompt, job_input, width, height, person_count):
    """Apply resolution-aware block swap, clean-speech bypass, and optional zero-rebuild knobs."""
    raw_swap = job_input.get("blocks_to_swap")
    if raw_swap is not None:
        if isinstance(raw_swap, bool) or not isinstance(raw_swap, int) or not (0 <= raw_swap <= 40):
            raise ValueError(f"blocks_to_swap must be an integer 0..40, got {raw_swap!r}")
        blocks_to_swap = raw_swap
    else:
        pixels = int(width) * int(height)
        if pixels <= 480 * 832:
            blocks_to_swap = 0
        elif person_count == "single":
            blocks_to_swap = 10
        else:
            blocks_to_swap = 20

    if "134" in prompt and prompt["134"].get("class_type") == "WanVideoBlockSwap":
        if blocks_to_swap == 0:
            if "122" in prompt and "block_swap_args" in prompt["122"].get("inputs", {}):
                del prompt["122"]["inputs"]["block_swap_args"]
            del prompt["134"]
        else:
            prompt["134"]["inputs"]["blocks_to_swap"] = blocks_to_swap

    clean_speech = job_input.get("clean_speech", True)
    if not isinstance(clean_speech, bool):
        raise ValueError(f"clean_speech must be a boolean, got {clean_speech!r}")
    if clean_speech:
        roformer_samplers = {
            nid: nd["inputs"].get("audio")
            for nid, nd in prompt.items()
            if nd.get("class_type") == "MelBandRoFormerSampler"
            and isinstance(nd.get("inputs", {}).get("audio"), list)
        }
        if roformer_samplers:
            for nd in prompt.values():
                inp = nd.get("inputs")
                if not isinstance(inp, dict):
                    continue
                for k, v in list(inp.items()):
                    if isinstance(v, list) and len(v) == 2 and str(v[0]) in roformer_samplers:
                        inp[k] = roformer_samplers[str(v[0])]
            for nid in list(prompt.keys()):
                if prompt[nid].get("class_type") in ("MelBandRoFormerSampler", "MelBandRoFormerModelLoader"):
                    del prompt[nid]

    scheduler = job_input.get("scheduler")
    if scheduler is not None:
        if scheduler not in ALLOWED_SCHEDULERS:
            raise ValueError(f"scheduler must be one of {ALLOWED_SCHEDULERS}, got {scheduler!r}")
        for nd in prompt.values():
            if nd.get("class_type") == "WanVideoSampler":
                nd.setdefault("inputs", {})["scheduler"] = scheduler

    tiled_vae = job_input.get("tiled_vae")
    if tiled_vae is not None:
        if not isinstance(tiled_vae, bool):
            raise ValueError(f"tiled_vae must be a boolean, got {tiled_vae!r}")
        if "192" in prompt and "tiled_vae" in prompt["192"].get("inputs", {}):
            prompt["192"]["inputs"]["tiled_vae"] = tiled_vae
        if "130" in prompt and "enable_vae_tiling" in prompt["130"].get("inputs", {}):
            prompt["130"]["inputs"]["enable_vae_tiling"] = tiled_vae

    eff_scheduler = None
    eff_steps = None
    for nd in prompt.values():
        if nd.get("class_type") == "WanVideoSampler":
            eff_scheduler = nd.get("inputs", {}).get("scheduler")
            eff_steps = nd.get("inputs", {}).get("steps")
            break

    return {
        "worker_version": "v7",
        "blocks_to_swap": blocks_to_swap,
        "clean_speech": clean_speech,
        "scheduler": eff_scheduler,
        "steps": eff_steps,
        "tiled_vae": tiled_vae if tiled_vae is not None else False,
    }


def _handler_impl(job, task_id):
    job_t0 = time.monotonic()
    job_input = job.get("input", {})

    # job_input을 로깅할 때 base64 데이터는 truncate해서 출력
    log_input = job_input.copy()
    for key in ["image_base64", "video_base64", "wav_base64", "wav_base64_2"]:
        if key in log_input:
            log_input[key] = truncate_base64_for_log(log_input[key])

    logger.info(f"Received job input: {log_input}")

    # 입력 타입과 인물 수 확인
    input_type = job_input.get("input_type", "image")  # "image" 또는 "video"
    person_count = job_input.get("person_count", "single")  # "single" 또는 "multi"

    logger.info(f"워크플로우 타입: {input_type}, 인물 수: {person_count}")

    # 워크플로우 파일 경로 결정
    workflow_path = get_workflow_path(input_type, person_count)
    logger.info(f"사용할 워크플로우: {workflow_path}")

    # 이미지/비디오 입력 처리
    media_path = None
    if input_type == "image":
        # 이미지 입력 처리 (image_path, image_url, image_base64 중 하나만 사용)
        if "image_path" in job_input:
            media_path = process_input(
                job_input["image_path"], task_id, "input_image.jpg", "path"
            )
        elif "image_url" in job_input:
            media_path = process_input(
                job_input["image_url"], task_id, "input_image.jpg", "url"
            )
        elif "image_base64" in job_input:
            media_path = process_input(
                job_input["image_base64"], task_id, "input_image.jpg", "base64"
            )
        else:
            # 기본값 사용
            media_path = process_input("/examples/image.jpg", task_id, "input_image.jpg", "path")
            logger.info("기본 이미지 파일을 사용합니다: /examples/image.jpg")
    else:  # video
        # 비디오 입력 처리 (video_path, video_url, video_base64 중 하나만 사용)
        if "video_path" in job_input:
            media_path = process_input(
                job_input["video_path"], task_id, "input_video.mp4", "path"
            )
        elif "video_url" in job_input:
            media_path = process_input(
                job_input["video_url"], task_id, "input_video.mp4", "url"
            )
        elif "video_base64" in job_input:
            media_path = process_input(
                job_input["video_base64"], task_id, "input_video.mp4", "base64"
            )
        else:
            # 기본값 사용 (비디오가 없는 경우 기본 이미지 사용)
            media_path = process_input("/examples/image.jpg", task_id, "input_image.jpg", "path")
            logger.info("기본 이미지 파일을 사용합니다: /examples/image.jpg")

    # 오디오 입력 처리 (wav_path, wav_url, wav_base64 중 하나만 사용)
    wav_path = None
    wav_path_2 = None  # 다중 인물용 두 번째 오디오

    if "wav_path" in job_input:
        wav_path = process_input(
            job_input["wav_path"], task_id, "input_audio.wav", "path"
        )
    elif "wav_url" in job_input:
        wav_path = process_input(
            job_input["wav_url"], task_id, "input_audio.wav", "url"
        )
    elif "wav_base64" in job_input:
        wav_path = process_input(
            job_input["wav_base64"], task_id, "input_audio.wav", "base64"
        )
    else:
        # 기본값 사용
        wav_path = process_input("/examples/audio.mp3", task_id, "input_audio.mp3", "path")
        logger.info("기본 오디오 파일을 사용합니다: /examples/audio.mp3")

    # 다중 인물용 두 번째 오디오 처리
    if person_count == "multi":
        if "wav_path_2" in job_input:
            wav_path_2 = process_input(
                job_input["wav_path_2"], task_id, "input_audio_2.wav", "path"
            )
        elif "wav_url_2" in job_input:
            wav_path_2 = process_input(
                job_input["wav_url_2"], task_id, "input_audio_2.wav", "url"
            )
        elif "wav_base64_2" in job_input:
            wav_path_2 = process_input(
                job_input["wav_base64_2"], task_id, "input_audio_2.wav", "base64"
            )
        else:
            # 기본값 사용 (첫 번째 오디오와 동일)
            wav_path_2 = wav_path
            logger.info("두 번째 오디오가 없어 첫 번째 오디오를 사용합니다.")

    # 필수 필드 검증 및 기본값 설정
    prompt_text = job_input.get("prompt", "A person talking naturally")
    width = job_input.get("width", 512)
    height = job_input.get("height", 512)

    audio_type = job_input.get("audio_type") or job_input.get("multi_audio_type") or "para"
    max_frame = job_input.get("max_frame")
    if max_frame is None:
        logger.info(
            "max_frame이 입력되지 않았습니다. 오디오 길이를 기반으로 자동 계산합니다."
        )
        max_frame = calculate_max_frames_from_audio(
            wav_path, wav_path_2 if person_count == "multi" else None, audio_type=audio_type
        )
    else:
        req_mf = int(max_frame)
        if req_mf > 1500:
            raise ValueError(f"Requested max_frame={req_mf} exceeds limit 1500")
        max_frame = max(81, req_mf)
        logger.info(f"사용자 지정 max_frame: {max_frame}")

    logger.info(
        f"워크플로우 설정: prompt='{prompt_text}', width={width}, height={height}, max_frame={max_frame}"
    )
    logger.info(f"미디어 경로: {media_path}")
    logger.info(f"오디오 경로: {wav_path}")
    if person_count == "multi":
        logger.info(f"두 번째 오디오 경로: {wav_path_2}")

    prompt = load_workflow(workflow_path)

    # ------------------------------------------------------------------
    # 동적 Force Offload 설정
    # ------------------------------------------------------------------
    # 1. 입력에서 force_offload 읽기 (기본값 True: 작은 GPU에서 OOM 방지)
    force_offload = job_input.get("force_offload", True)
    logger.info(f"🔧 설정: force_offload={force_offload}")

    # 2. WanVideoSampler 노드에 force_offload 파라미터 주입
    sampler_node_id = None
    preferred_id = "128"

    # 효율성을 위해 먼저 선호 ID(128) 확인
    if preferred_id in prompt and prompt[preferred_id].get("class_type") == "WanVideoSampler":
        sampler_node_id = preferred_id
    else:
        # ID가 다른 경우 class type으로 검색 (폴백)
        for node_id, node_data in prompt.items():
            if node_data.get("class_type") == "WanVideoSampler":
                sampler_node_id = node_id
                break

    # sampler 노드를 찾은 경우 force_offload 파라미터 주입
    if sampler_node_id:
        # setdefault를 사용하여 'inputs' 딕셔너리가 없으면 생성
        inputs = prompt[sampler_node_id].setdefault("inputs", {})
        inputs["force_offload"] = force_offload
        if job_input.get("seed") is not None:
            inputs["seed"] = int(job_input["seed"])
        if job_input.get("steps") is not None:
            raw_steps = job_input["steps"]
            if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or not (2 <= raw_steps <= 30):
                raise ValueError(f"steps must be an integer 2..30, got {raw_steps!r}")
            inputs["steps"] = raw_steps
        logger.info(f"✅ 노드 {sampler_node_id} (WanVideoSampler) 업데이트됨: force_offload={force_offload}")
    else:
        logger.warning("⚠️ 경고: WanVideoSampler 노드를 찾을 수 없습니다. 워크플로우 기본값을 사용합니다.")
    # ------------------------------------------------------------------

    # 파일 존재 여부 확인
    if not os.path.exists(media_path):
        logger.error(f"미디어 파일이 존재하지 않습니다: {media_path}")
        return {"error": f"미디어 파일을 찾을 수 없습니다: {media_path}"}

    if not os.path.exists(wav_path):
        logger.error(f"오디오 파일이 존재하지 않습니다: {wav_path}")
        return {"error": f"오디오 파일을 찾을 수 없습니다: {wav_path}"}

    if person_count == "multi" and wav_path_2 and not os.path.exists(wav_path_2):
        logger.error(f"두 번째 오디오 파일이 존재하지 않습니다: {wav_path_2}")
        return {"error": f"두 번째 오디오 파일을 찾을 수 없습니다: {wav_path_2}"}

    logger.info(f"미디어 파일 크기: {os.path.getsize(media_path)} bytes")
    logger.info(f"오디오 파일 크기: {os.path.getsize(wav_path)} bytes")
    if person_count == "multi" and wav_path_2:
        logger.info(f"두 번째 오디오 파일 크기: {os.path.getsize(wav_path_2)} bytes")

    # 워크플로우 노드 설정 (ComfyUI input 상대 경로 사용)
    if input_type == "image":
        # I2V 워크플로우: 이미지 입력 설정
        prompt["284"]["inputs"]["image"] = comfy_input_name(media_path)
    else:
        # V2V 워크플로우: 비디오 입력 설정
        prompt["228"]["inputs"]["video"] = comfy_input_name(media_path)

    # 공통 설정
    prompt["125"]["inputs"]["audio"] = comfy_input_name(wav_path)
    prompt["241"]["inputs"]["positive_prompt"] = prompt_text
    prompt["245"]["inputs"]["value"] = width
    prompt["246"]["inputs"]["value"] = height

    prompt["270"]["inputs"]["value"] = max_frame

    # 다중 인물용 두 번째 오디오 설정
    if person_count == "multi":
        # 워크플로우 타입에 따라 두 번째 오디오 노드 설정
        if input_type == "image":  # I2V_multi.json의 경우
            if "307" in prompt:
                prompt["307"]["inputs"]["audio"] = comfy_input_name(wav_path_2)
        else:  # V2V_multi.json의 경우
            if "313" in prompt:
                prompt["313"]["inputs"]["audio"] = comfy_input_name(wav_path_2)
        if audio_type in ("para", "add") and "194" in prompt:
            prompt["194"]["inputs"]["multi_audio_type"] = audio_type
        if "900" in prompt and "bboxes" in job_input and job_input["bboxes"] is not None:
            prompt["900"]["inputs"]["boxes_json"] = json.dumps(job_input["bboxes"], allow_nan=False)

    if os.path.exists("/tmp/disable_sageattn") and "122" in prompt:
        logger.warning("SageAttention disabled by startup preflight; switching node 122 to sdpa")
        prompt["122"]["inputs"]["attention_mode"] = "sdpa"

    v7_metrics = apply_v7_optimizations(prompt, job_input, width, height, person_count)
    v7_metrics["attention_mode"] = prompt.get("122", {}).get("inputs", {}).get("attention_mode")
    v7_metrics["width"] = int(width)
    v7_metrics["height"] = int(height)
    v7_metrics["max_frame"] = int(max_frame)
    v7_metrics["person_count"] = person_count
    logger.info(f"🚀 v7 optimizations applied: {v7_metrics}")

    ws_url = f"ws://{server_address}:8188/ws?clientId={client_id}"
    logger.info(f"Connecting to WebSocket: {ws_url}")

    # 먼저 HTTP 연결이 가능한지 확인
    http_url = f"http://{server_address}:8188/"
    logger.info(f"Checking HTTP connection to: {http_url}")

    # HTTP 연결 확인 (최대 1분)
    max_http_attempts = 180
    for http_attempt in range(max_http_attempts):
        try:
            response = urllib.request.urlopen(http_url, timeout=5)
            logger.info(f"HTTP 연결 성공 (시도 {http_attempt+1})")
            break
        except Exception as e:
            logger.warning(
                f"HTTP 연결 실패 (시도 {http_attempt+1}/{max_http_attempts}): {e}"
            )
            if http_attempt == max_http_attempts - 1:
                raise Exception(
                    "ComfyUI 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요."
                )
            time.sleep(1)

    ws = websocket.WebSocket()
    # 웹소켓 연결 시도 (최대 3분)
    max_attempts = int(180 / 5)  # 3분 (1초에 한 번씩 시도)
    for attempt in range(max_attempts):
        try:
            ws.connect(ws_url)
            logger.info(f"웹소켓 연결 성공 (시도 {attempt+1})")
            break
        except Exception as e:
            logger.warning(f"웹소켓 연결 실패 (시도 {attempt+1}/{max_attempts}): {e}")
            if attempt == max_attempts - 1:
                raise Exception("웹소켓 연결 시간 초과 (3분)")
            time.sleep(5)
    videos = get_videos(ws, prompt, input_type, person_count)
    ws.close()
    logger.info("웹소켓 연결 종료")

    # 비디오가 없는 경우 처리
    output_video_path = None
    logger.info("출력 비디오 검색 중...")

    if videos.get("131"):
        cand = videos["131"]
        audio_vids = [p for p in cand if "-audio" in os.path.basename(p).lower()]
        if audio_vids:
            output_video_path = audio_vids[0]
        else:
            # Verify via ffprobe that fallback candidate actually has an audio stream
            output_video_path = cand[-1]
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", output_video_path],
                capture_output=True, text=True, timeout=15,
            )
            if not probe.stdout.strip():
                raise RuntimeError(f"VHS node 131 produced no audio-muxed MP4: {cand!r}")
        logger.info(f"노드 131에서 출력 비디오 발견: {output_video_path}")
    else:
        for node_id in videos:
            if videos[node_id]:
                output_video_path = videos[node_id][0]
                logger.info(f"노드 {node_id}에서 출력 비디오 발견: {output_video_path}")
                break
            else:
                logger.info(f"노드 {node_id}는 비어있음")

    if not output_video_path:
        logger.error("출력 비디오를 찾을 수 없습니다. 모든 노드가 비어있습니다.")
        return {"error": "비디오를 찾을 수 없습니다."}

    # 비디오 파일 존재 여부 확인
    if not os.path.exists(output_video_path):
        logger.error(f"출력 비디오 파일이 존재하지 않습니다: {output_video_path}")
        return {"error": f"비디오 파일을 찾을 수 없습니다: {output_video_path}"}

    # network_volume 파라미터 확인
    use_network_volume = job_input.get("network_volume", False)
    logger.info(f"네트워크 볼륨 사용 여부: {use_network_volume}")

    if use_network_volume:
        # 네트워크 볼륨 사용: 파일 복사
        logger.info("네트워크 볼륨에 비디오 복사 시작")
        try:
            # 결과 비디오 파일 경로 생성
            output_filename = f"infinitetalk_{task_id}.mp4"
            output_path = f"/runpod-volume/{output_filename}"
            logger.info(f"원본 파일: {output_video_path}")
            logger.info(f"대상 경로: {output_path}")

            # 원본 파일 크기 확인
            source_file_size = os.path.getsize(output_video_path)
            logger.info(f"원본 파일 크기: {source_file_size} bytes")

            # 파일 복사 (shutil.copy2는 메타데이터도 함께 복사)
            shutil.copy2(output_video_path, output_path)
            logger.info("파일 복사 완료")

            # 복사된 파일 크기 확인
            copied_file_size = os.path.getsize(output_path)
            logger.info(f"복사된 파일 크기: {copied_file_size} bytes")

            if source_file_size == copied_file_size:
                logger.info(
                    f"✅ 결과 비디오를 '{output_path}'에 성공적으로 복사했습니다"
                )
            else:
                logger.warning(
                    f"⚠️ 파일 크기가 일치하지 않습니다: 원본={source_file_size}, 복사본={copied_file_size}"
                )

            v7_metrics.update(get_gpu_system_stats())
            v7_metrics["video_bytes"] = source_file_size
            v7_metrics["elapsed_s"] = round(time.monotonic() - job_t0, 2)
            return {"video_path": output_path, "metrics": v7_metrics}

        except Exception as e:
            logger.error(f"❌ 비디오 복사 실패: {e}")
            return {"error": f"비디오 복사 실패: {e}"}
    else:
        # 네트워크 볼륨 미사용: Base64 인코딩하여 반환
        logger.info("Base64 인코딩 시작")
        logger.info(f"비디오 파일 경로: {output_video_path}")

        try:
            # 파일 크기 확인
            file_size = os.path.getsize(output_video_path)
            logger.info(f"원본 파일 크기: {file_size} bytes")

            # 파일을 읽어 base64 인코딩
            with open(output_video_path, "rb") as f:
                video_data = base64.b64encode(f.read()).decode("utf-8")

            encoded_size = len(video_data)
            logger.info(f"Base64 인코딩 완료: {encoded_size} 문자")
            logger.info(
                f"✅ Base64 인코딩된 비디오 반환: {truncate_base64_for_log(video_data)}"
            )
            v7_metrics.update(get_gpu_system_stats())
            v7_metrics["video_bytes"] = file_size
            v7_metrics["elapsed_s"] = round(time.monotonic() - job_t0, 2)
            return {"video": video_data, "metrics": v7_metrics}

        except Exception as e:
            logger.error(f"❌ Base64 인코딩 실패: {e}")
            return {"error": f"Base64 인코딩 실패: {e}"}


def _cleanup_task_files(task_id):
    if os.path.isdir(task_id):
        shutil.rmtree(task_id, ignore_errors=True)
    if os.path.isdir(COMFY_INPUT_DIR):
        prefix = f"{task_id}_"
        for fname in os.listdir(COMFY_INPUT_DIR):
            if fname.startswith(prefix):
                try:
                    os.remove(os.path.join(COMFY_INPUT_DIR, fname))
                except OSError:
                    pass


def handler(job):
    task_id = f"task_{uuid.uuid4()}"
    try:
        return _handler_impl(job, task_id)
    finally:
        _cleanup_task_files(task_id)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

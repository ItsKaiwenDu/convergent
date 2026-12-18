import json
import shutil
import subprocess
from pathlib import Path
from customs.run_command import apply_ffmpeg_thread_limit, run_command, which_cached
from customs.hwaccel import get_video_encoder, get_hwaccel_cmd_parts

_STREAM_COPY_ALLOWLIST = {
    "MP4": (
        {"h264", "hevc", "mpeg4"},
        {"aac", "mp3", "ac3", "eac3", "alac"},
    ),
    "MOV": (
        {"h264", "hevc", "mpeg4", "prores"},
        {"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le"},
    ),
    "MKV": (
        {"h264", "hevc", "vp8", "vp9", "av1", "mpeg4", "prores"},
        {"aac", "mp3", "opus", "vorbis", "flac", "pcm_s16le", "pcm_s24le", "ac3", "eac3", "alac"},
    ),
}

_AUDIO_EXTRACT_COPY_ALLOWLIST = {
    "MP3": {"mp3"},
    "M4A": {"aac"},
    "AAC": {"aac"},
    "FLAC": {"flac"},
    "OGG": {"opus", "vorbis"},
}


def _probe_stream_codecs(source: Path):
    """Return (video_codecs, audio_codecs) sets via ffprobe, or (None, None) if unavailable."""
    if not which_cached("ffprobe", shutil.which):
        return None, None
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name",
                "-of", "json",
                str(source),
            ],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            return None, None
        data = json.loads(res.stdout or "{}")
        v_codecs = set()
        a_codecs = set()
        for stream in data.get("streams") or []:
            ctype = (stream.get("codec_type") or "").lower()
            cname = (stream.get("codec_name") or "").lower()
            if ctype == "video" and cname:
                v_codecs.add(cname)
            elif ctype == "audio" and cname:
                a_codecs.add(cname)
        return v_codecs, a_codecs
    except Exception:
        return None, None


def _can_stream_copy(source: Path, target_upper: str) -> bool:
    """Return True when source codecs can be losslessly stream-copied into target container."""
    allowed = _STREAM_COPY_ALLOWLIST.get(target_upper)
    if not allowed:
        return False
    v_codecs, a_codecs = _probe_stream_codecs(source)
    if not v_codecs:
        return False
    allowed_v, allowed_a = allowed
    return v_codecs.issubset(allowed_v) and a_codecs.issubset(allowed_a)


_ORIGINAL_CAN_STREAM_COPY = _can_stream_copy


def _plan_stream_copy(source: Path, target_upper: str):
    """Return (copy_mode, v_codecs) where copy_mode is 'full', 'video_only', or 'none'."""
    allowed = _STREAM_COPY_ALLOWLIST.get(target_upper)
    if not allowed:
        return "none", set()
    if _can_stream_copy is not _ORIGINAL_CAN_STREAM_COPY:
        return ("full", set()) if _can_stream_copy(source, target_upper) else ("none", set())
    v_codecs, a_codecs = _probe_stream_codecs(source)
    if not v_codecs:
        return "none", set()
    allowed_v, allowed_a = allowed
    if not v_codecs.issubset(allowed_v):
        return "none", v_codecs
    if a_codecs.issubset(allowed_a):
        return "full", v_codecs
    return "video_only", v_codecs

def required_dependencies(source_format, target_format, **options):
    return ["ffmpeg"]


def convert_video(source, target_ext, fps=None, bitrate=None, hwaccel="auto"):
    output = source.with_suffix(f".{target_ext.lower()}")
    target_upper = target_ext.upper()
    cmd = ["ffmpeg", "-i", str(source), "-y", "-loglevel", "error"]

    if target_upper in ("MP4", "MOV", "MKV", "AVI"):
        probed_a_codecs = None
        did_probe = False
        allowed = _STREAM_COPY_ALLOWLIST.get(target_upper)

        if fps is None and bitrate is None:
            if allowed and _can_stream_copy is _ORIGINAL_CAN_STREAM_COPY:
                v_codecs, probed_a_codecs = _probe_stream_codecs(source)
                did_probe = True
                if v_codecs:
                    allowed_v, allowed_a = allowed
                    if v_codecs.issubset(allowed_v):
                        copy_mode = "full" if probed_a_codecs.issubset(allowed_a) else "video_only"
                    else:
                        copy_mode = "none"
                else:
                    copy_mode = "none"
                    v_codecs = set()
            else:
                copy_mode, v_codecs = _plan_stream_copy(source, target_upper)

            if copy_mode == "full":
                copy_cmd = [
                    "ffmpeg", "-i", str(source), "-y", "-loglevel", "error",
                    "-map", "0:v", "-map", "0:a?",
                ]
                if target_upper == "MKV":
                    copy_cmd += ["-map", "0:s?"]
                if target_upper == "MP4" and "hevc" in v_codecs:
                    copy_cmd += ["-tag:v", "hvc1"]
                copy_cmd += ["-c", "copy", str(output)]
                copy_ok, _ = run_command(apply_ffmpeg_thread_limit(copy_cmd))
                if copy_ok:
                    return True, ""
            elif copy_mode == "video_only":
                hybrid_cmd = [
                    "ffmpeg", "-i", str(source), "-y", "-loglevel", "error",
                    "-map", "0:v", "-map", "0:a?",
                ]
                if target_upper == "MKV":
                    hybrid_cmd += ["-map", "0:s?"]
                if target_upper == "MP4" and "hevc" in v_codecs:
                    hybrid_cmd += ["-tag:v", "hvc1"]
                hybrid_cmd += ["-c:v", "copy", "-c:a", "aac"]
                if target_upper == "MKV":
                    hybrid_cmd += ["-c:s", "copy"]
                hybrid_cmd += [str(output)]
                hybrid_ok, _ = run_command(apply_ffmpeg_thread_limit(hybrid_cmd))
                if hybrid_ok:
                    return True, ""

        can_copy_audio = False
        if fps is None and allowed is not None:
            if not did_probe and _can_stream_copy is _ORIGINAL_CAN_STREAM_COPY:
                _, probed_a_codecs = _probe_stream_codecs(source)
                did_probe = True
            if probed_a_codecs and probed_a_codecs.issubset(allowed[1]):
                can_copy_audio = True

        audio_codec_flag = "copy" if can_copy_audio else "aac"

        encoder, extra_flags, mode_tag = get_video_encoder(target_upper, hwaccel)
        if bitrate:
            filtered_flags = []
            skip_next = False
            for flag in extra_flags:
                if skip_next:
                    skip_next = False
                    continue
                if flag in ("-b:v", "-q:v"):
                    skip_next = True
                    continue
                filtered_flags.append(flag)
            extra_flags = filtered_flags

        pre_input_flags, extra_vf_filters, post_flags = get_hwaccel_cmd_parts(encoder, extra_flags)

        map_flags = ["-map", "0:v", "-map", "0:a?"]
        sub_flags = ["-map", "0:s?", "-c:s", "copy"] if target_upper == "MKV" else []

        def _build_transcode_cmd(enc, pre_f, vf_f, post_f, a_codec):
            t_cmd = ["ffmpeg"] + pre_f + ["-i", str(source), "-y", "-loglevel", "error"] + map_flags
            if vf_f:
                t_cmd += ["-vf", ",".join(vf_f)]
            t_cmd += ["-c:v", enc] + post_f + ["-c:a", a_codec] + sub_flags
            if fps:
                t_cmd += ["-r", str(fps)]
            if bitrate:
                t_cmd += ["-b:v", str(bitrate)]
            t_cmd.append(str(output))
            return apply_ffmpeg_thread_limit(t_cmd)

        transcode_cmd = _build_transcode_cmd(encoder, pre_input_flags, extra_vf_filters, post_flags, audio_codec_flag)

        success, err = run_command(transcode_cmd)
        if success:
            return True, ""

        # If audio stream copy failed during software transcode, retry re-encoding audio to AAC
        if encoder == "libx264" and can_copy_audio:
            retry_cmd = _build_transcode_cmd(encoder, pre_input_flags, extra_vf_filters, post_flags, "aac")
            success_retry, err_retry = run_command(retry_cmd)
            if success_retry:
                return True, ""
            return False, err_retry

        # Hardware transcode failed; fallback to software libx264 (preserving audio stream copy when possible)
        if encoder != "libx264":
            def _build_sw_fallback(a_codec):
                fb_cmd = [
                    "ffmpeg", "-i", str(source), "-y", "-loglevel", "error", *map_flags,
                    "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", a_codec,
                    *sub_flags,
                ]
                if fps:
                    fb_cmd += ["-r", str(fps)]
                if bitrate:
                    fb_cmd += ["-b:v", str(bitrate)]
                fb_cmd.append(str(output))
                return apply_ffmpeg_thread_limit(fb_cmd)

            success_fb, err_fb = run_command(_build_sw_fallback(audio_codec_flag))
            if not success_fb and can_copy_audio:
                success_fb, err_fb = run_command(_build_sw_fallback("aac"))
            if success_fb:
                return True, ""
            return False, f"Hardware encoding failed ({err}); software fallback also failed ({err_fb})"
        return False, err

    elif target_upper == "WEBM":
        if bitrate:
            cmd += ["-c:v", "libvpx-vp9", "-row-mt", "1", "-cpu-used", "4", "-c:a", "libopus"]
        else:
            cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "30", "-row-mt", "1", "-cpu-used", "4", "-c:a", "libopus"]
        if fps:
            cmd += ["-r", str(fps)]
        if bitrate:
            cmd += ["-b:v", str(bitrate)]
    elif target_upper == "GIF":
        vf_prefix = f"fps={fps}," if fps else ""
        filter_complex = (
            f"{vf_prefix}scale=480:-1:flags=lanczos,split[s0][s1];"
            "[s0]palettegen=reserve_transparent=on:stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
        )
        cmd += ["-filter_complex", filter_complex]
    elif target_upper in ("MP3", "M4A", "AAC", "OGG", "WAV", "FLAC"):
        b_val = None
        if bitrate is not None and target_upper in ("MP3", "M4A", "AAC", "OGG"):
            from modules.audio import parse_audio_bitrate
            valid, b_val = parse_audio_bitrate(bitrate)
            if not valid or not b_val:
                return False, f"Invalid bitrate '{bitrate}'. Examples of valid bitrates: '128k', '192k', '256k', '320k', '256000'."

        allowed_extract = _AUDIO_EXTRACT_COPY_ALLOWLIST.get(target_upper)
        if bitrate is None and allowed_extract:
            _, a_codecs = _probe_stream_codecs(source)
            if a_codecs and len(a_codecs) == 1 and a_codecs.issubset(allowed_extract):
                copy_audio_cmd = apply_ffmpeg_thread_limit([
                    "ffmpeg", "-i", str(source), "-y", "-loglevel", "error",
                    "-vn", "-c:a", "copy", str(output),
                ])
                copy_ok, _ = run_command(copy_audio_cmd)
                if copy_ok:
                    return True, ""

        if target_upper == "MP3":
            if b_val:
                cmd += ["-vn", "-acodec", "libmp3lame", "-b:a", b_val]
            else:
                cmd += ["-vn", "-acodec", "libmp3lame", "-q:a", "2"]
        elif target_upper == "WAV":
            cmd += ["-vn", "-acodec", "pcm_s16le"]
        elif target_upper == "M4A":
            if b_val:
                cmd += ["-vn", "-acodec", "aac", "-b:a", b_val]
            else:
                cmd += ["-vn", "-acodec", "aac", "-q:a", "2"]
        elif target_upper == "AAC":
            if b_val:
                cmd += ["-vn", "-c:a", "aac", "-b:a", b_val]
            else:
                cmd += ["-vn", "-c:a", "aac", "-b:a", "192k"]
        elif target_upper == "FLAC":
            cmd += ["-vn", "-c:a", "flac"]
        elif target_upper == "OGG":
            from modules.audio import get_ogg_audio_encoder_args
            cmd += ["-vn"] + get_ogg_audio_encoder_args()
            if b_val:
                cmd += ["-b:a", b_val]

    cmd.append(str(output))
    return run_command(apply_ffmpeg_thread_limit(cmd))


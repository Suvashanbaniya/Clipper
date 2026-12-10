"""Authorized social media publishing adapters for Shorts, Reels, and TikTok."""

from pathlib import Path
import sys
import time
from typing import Any

import requests

# Make this module's directory and the repository root available when loaded directly.
PYTHON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
for import_path in (PYTHON_DIR, PROJECT_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from config.settings import get_settings  # type: ignore[import-not-found]
from python.utils.job_store import JobStore
from video_analyzer import inspect_video


SUPPORTED_PLATFORMS = {
    "youtube_shorts",
    "instagram_reels",
    "tiktok",
    "facebook_reels",
}


def get_platform_requirements() -> dict[str, dict[str, Any]]:
    """Document official API prerequisites, OAuth scopes, and review requirements."""
    return {
        "youtube_shorts": {
            "api": "YouTube Data API v3 (videos.insert)",
            "max_duration_seconds": 60,
            "requirements": [
                "Google Cloud project with YouTube Data API v3 enabled",
                "OAuth 2.0 client credentials & user consent token with youtube.upload scope",
                "Google OAuth app verification required for public/unrestricted quota (unverified apps lock uploads to private)",
            ],
        },
        "instagram_reels": {
            "api": "Meta Instagram Graph API (media + media_publish)",
            "max_duration_seconds": 90,
            "requirements": [
                "Instagram Professional (Business or Creator) account linked to a Facebook Page",
                "Meta App Review approval for instagram_basic and instagram_content_publish",
                "Publicly reachable HTTPS video_url (Meta pulls the MP4 from a public URL)",
            ],
        },
        "tiktok": {
            "api": "TikTok Content Posting API v2 (/v2/post/publish/video/init/)",
            "max_duration_seconds": 600,
            "requirements": [
                "Registered TikTok for Developers application",
                "App Audit/Review approval for video.publish scope (sandbox apps restrict visibility to private/self)",
                "OAuth 2.0 user access token",
            ],
        },
        "facebook_reels": {
            "api": "Meta Facebook Graph API (Page video_reels endpoint)",
            "max_duration_seconds": 90,
            "requirements": [
                "Facebook Page (personal profiles are not supported via Graph API)",
                "Meta App Review approval for pages_manage_posts and pages_read_engagement",
                "Page Access Token",
            ],
        },
    }


def _request_with_retry(
    method: str,
    url: str,
    *,
    retries: int = 2,
    timeout: int = 60,
    **kwargs: Any,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = int(response.headers.get("Retry-After", 2 * (attempt + 1)))
                if attempt < retries:
                    time.sleep(min(retry_after, 15))
                    continue
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Publishing HTTP request failed: {last_error}") from last_error


class SocialPublisher:
    """Publishes vertical MP4 clips via official APIs with strict authorization and dry-run safety."""

    def __init__(self, job_store: JobStore | None = None):
        self.settings = get_settings()
        self.job_store = job_store

    def validate_clip_for_platform(self, clip_path: Path, platform: str) -> dict[str, Any]:
        """Verify local MP4 exists and satisfies platform duration/format constraints."""
        if platform not in SUPPORTED_PLATFORMS:
            raise ValueError(
                f"Unsupported platform '{platform}'. Choose from: {sorted(SUPPORTED_PLATFORMS)}"
            )
        if not clip_path.is_file():
            raise FileNotFoundError(f"Clip file not found: {clip_path}")
        if clip_path.suffix.lower() != ".mp4":
            raise ValueError("Only MP4 files are supported for social media publishing.")

        info = inspect_video(str(clip_path))
        max_dur = get_platform_requirements()[platform]["max_duration_seconds"]
        if info["duration"] > max_dur + 0.5:
            raise ValueError(
                f"Clip duration ({info['duration']:.1f}s) exceeds {platform} limit ({max_dur}s)."
            )
        return info

    def publish(
        self,
        *,
        clip_path: str | Path,
        platform: str,
        metadata: dict[str, Any],
        authorized: bool = False,
        dry_run: bool = True,
        scheduled_publish_time: str | None = None,
        public_video_url: str | None = None,
        access_token: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Upload or dry-run a short-form clip to a supported platform.

        External uploads are blocked unless BOTH authorized=True, dry_run=False,
        and ALLOW_EXTERNAL_PUBLISH=true in settings.
        """
        path = Path(clip_path)
        video_info = self.validate_clip_for_platform(path, platform)
        platform_meta = (metadata.get("platforms") or {}).get(platform, {})

        if dry_run or not authorized or not self.settings.allow_external_publish:
            status = "dry_run" if dry_run else "blocked_unauthorized"
            reason = (
                "Dry-run mode enabled; no external upload performed."
                if dry_run
                else (
                    "External publishing is blocked. Both authorized=True and "
                    "ALLOW_EXTERNAL_PUBLISH=true are required."
                )
            )
            payload = {
                "status": status,
                "platform": platform,
                "clip_path": str(path),
                "duration": video_info["duration"],
                "resolution": f"{video_info['width']}x{video_info['height']}",
                "scheduled_publish_time": scheduled_publish_time,
                "prepared_metadata": platform_meta or metadata,
                "published_url": None,
                "message": reason,
            }
            if self.job_store:
                self.job_store.record_publish(
                    job_id=job_id,
                    clip_path=str(path),
                    platform=platform,
                    status=status,
                    response=payload,
                )
            return payload

        if platform == "youtube_shorts":
            result = self._publish_youtube_shorts(
                path,
                metadata,
                access_token=access_token,
                scheduled_publish_time=scheduled_publish_time,
            )
        elif platform == "instagram_reels":
            result = self._publish_instagram_reels(
                metadata,
                public_video_url=public_video_url,
                access_token=access_token,
            )
        elif platform == "facebook_reels":
            result = self._publish_facebook_reels(
                path,
                metadata,
                access_token=access_token,
            )
        elif platform == "tiktok":
            result = self._publish_tiktok(
                path,
                metadata,
                access_token=access_token,
            )
        else:
            raise ValueError(f"Unsupported platform: {platform}")

        if self.job_store:
            self.job_store.record_publish(
                job_id=job_id,
                clip_path=str(path),
                platform=platform,
                status=result.get("status", "published"),
                published_url=result.get("published_url"),
                response=result,
            )
        return result

    def _publish_youtube_shorts(
        self,
        clip_path: Path,
        metadata: dict[str, Any],
        *,
        access_token: str | None = None,
        scheduled_publish_time: str | None = None,
    ) -> dict[str, Any]:
        token = access_token
        if not token:
            raise PermissionError(
                "YouTube OAuth2 access_token is required for videos.insert upload. "
                "See README.md for OAuth2 setup."
            )

        yt_meta = (metadata.get("platforms") or {}).get("youtube_shorts", {})
        title = str(yt_meta.get("title") or metadata.get("title") or "Short Clip")[:100]
        description = str(yt_meta.get("description") or metadata.get("description") or "")
        tags = yt_meta.get("tags") or [h.lstrip("#") for h in metadata.get("hashtags", [])]

        status_block: dict[str, Any] = {
            "privacyStatus": "private" if scheduled_publish_time else "public",
            "selfDeclaredMadeForKids": False,
        }
        if scheduled_publish_time:
            status_block["publishAt"] = scheduled_publish_time

        init_resp = _request_with_retry(
            "POST",
            "https://www.googleapis.com/upload/youtube/v3/videos",
            params={"part": "snippet,status", "uploadType": "resumable"},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={
                "snippet": {
                    "title": title,
                    "description": description,
                    "tags": tags,
                    "categoryId": "24",
                },
                "status": status_block,
            },
        )
        upload_url = init_resp.headers.get("Location")
        if not upload_url:
            raise RuntimeError("YouTube resumable upload did not return an upload Location URL.")

        with clip_path.open("rb") as video_stream:
            upload_resp = _request_with_retry(
                "PUT",
                upload_url,
                headers={"Content-Type": "video/mp4"},
                data=video_stream,
                timeout=300,
            )

        body = upload_resp.json()
        video_id = body.get("id")
        return {
            "status": "published",
            "platform": "youtube_shorts",
            "video_id": video_id,
            "published_url": f"https://youtube.com/shorts/{video_id}" if video_id else None,
            "response": body,
        }

    def _publish_instagram_reels(
        self,
        metadata: dict[str, Any],
        *,
        public_video_url: str | None = None,
        access_token: str | None = None,
    ) -> dict[str, Any]:
        token = access_token or self.settings.instagram_access_token
        ig_user_id = self.settings.instagram_ig_user_id
        if not token or not ig_user_id:
            raise PermissionError(
                "INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_IG_USER_ID are required for Instagram Reels."
            )
        if not public_video_url:
            raise ValueError(
                "Instagram Graph API requires a publicly reachable HTTPS video_url."
            )

        ig_meta = (metadata.get("platforms") or {}).get("instagram_reels", {})
        caption = str(ig_meta.get("caption") or metadata.get("description") or "")

        container_resp = _request_with_retry(
            "POST",
            f"https://graph.facebook.com/v21.0/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": public_video_url,
                "caption": caption,
                "access_token": token,
            },
        )
        creation_id = container_resp.json().get("id")
        if not creation_id:
            raise RuntimeError("Instagram Graph API did not return a container creation ID.")

        publish_resp = _request_with_retry(
            "POST",
            f"https://graph.facebook.com/v21.0/{ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": token},
        )
        media_id = publish_resp.json().get("id")
        return {
            "status": "published",
            "platform": "instagram_reels",
            "media_id": media_id,
            "published_url": f"https://www.instagram.com/reel/{media_id}/" if media_id else None,
            "response": publish_resp.json(),
        }

    def _publish_facebook_reels(
        self,
        clip_path: Path,
        metadata: dict[str, Any],
        *,
        access_token: str | None = None,
    ) -> dict[str, Any]:
        token = access_token or self.settings.facebook_access_token
        page_id = self.settings.facebook_page_id
        if not token or not page_id:
            raise PermissionError(
                "FACEBOOK_ACCESS_TOKEN and FACEBOOK_PAGE_ID are required for Facebook Reels."
            )

        fb_meta = (metadata.get("platforms") or {}).get("facebook_reels", {})
        description = str(fb_meta.get("description") or metadata.get("description") or "")

        init_resp = _request_with_retry(
            "POST",
            f"https://graph.facebook.com/v21.0/{page_id}/video_reels",
            data={"upload_phase": "start", "access_token": token},
        )
        init_data = init_resp.json()
        video_id = init_data.get("video_id")
        upload_url = init_data.get("upload_url")
        if not video_id or not upload_url:
            raise RuntimeError("Facebook Reels start phase did not return video_id/upload_url.")

        file_size = clip_path.stat().st_size
        with clip_path.open("rb") as stream:
            _request_with_retry(
                "POST",
                upload_url,
                headers={
                    "Authorization": f"OAuth {token}",
                    "offset": "0",
                    "file_size": str(file_size),
                },
                data=stream,
                timeout=300,
            )

        finish_resp = _request_with_retry(
            "POST",
            f"https://graph.facebook.com/v21.0/{page_id}/video_reels",
            data={
                "upload_phase": "finish",
                "video_id": video_id,
                "video_state": "PUBLISHED",
                "description": description,
                "access_token": token,
            },
        )
        return {
            "status": "published",
            "platform": "facebook_reels",
            "video_id": video_id,
            "published_url": f"https://www.facebook.com/reel/{video_id}" if video_id else None,
            "response": finish_resp.json(),
        }

    def _publish_tiktok(
        self,
        clip_path: Path,
        metadata: dict[str, Any],
        *,
        access_token: str | None = None,
    ) -> dict[str, Any]:
        token = access_token or self.settings.tiktok_access_token
        if not token:
            raise PermissionError("TIKTOK_ACCESS_TOKEN is required for TikTok Content Posting API.")

        tt_meta = (metadata.get("platforms") or {}).get("tiktok", {})
        caption = str(tt_meta.get("caption") or metadata.get("title") or "")[:300]
        file_size = clip_path.stat().st_size

        init_resp = _request_with_retry(
            "POST",
            "https://open.tiktokapis.com/v2/post/publish/video/init/",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={
                "post_info": {
                    "title": caption,
                    "privacy_level": "SELF_ONLY",
                },
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": file_size,
                    "chunk_size": file_size,
                    "total_chunk_count": 1,
                },
            },
        )
        data = init_resp.json().get("data", {})
        upload_url = data.get("upload_url")
        publish_id = data.get("publish_id")
        if not upload_url:
            raise RuntimeError("TikTok init did not return an upload_url.")

        with clip_path.open("rb") as stream:
            _request_with_retry(
                "PUT",
                upload_url,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Range": f"bytes 0-{file_size - 1}/{file_size}",
                },
                data=stream,
                timeout=300,
            )

        return {
            "status": "published",
            "platform": "tiktok",
            "publish_id": publish_id,
            "published_url": None,
            "response": init_resp.json(),
        }

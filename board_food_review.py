"""Shared, source-bound board/food review. Co-occurrence never proves contact."""
import hashlib

from region_response_validation import validate_region_response

PROMPT = ("Ignore subtitles. Locate visible cutting boards and visible food (including food lying on a board). "
          "Return JSON only with keys boards and food; each value is a list of bounding boxes "
          "[x1,y1,x2,y2], normalized integers 0 to 1000. Empty lists if absent. "
          "Do not include hands, knives, paper, clipboards, documents or screens as boards or food.")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def image_identity(image):
    rgb = image.convert('RGB')
    return {'width': rgb.width, 'height': rgb.height, 'pixel_hash_kind': 'decoded_rgb_uint8',
            'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}


def make_review(raw, source, *, error=None, revision=None, elapsed_seconds=None):
    validation = validate_region_response(raw, fields=('boards', 'food'))
    valid = validation['valid'] and error is None
    boxes = validation['normalized_boxes'] if valid else None
    return {
        'schema_version': 1, 'performed': error != 'frame_read_failed',
        'scope': 'source_frame_only', 'source': dict(source),
        'prompt_sha256': hashlib.sha256(PROMPT.encode('utf-8')).hexdigest(),
        'model_revision': revision, 'elapsed_seconds': elapsed_seconds,
        'raw': raw, 'raw_sha256': validation['raw_sha256'],
        'valid': valid, 'error': error,
        'errors': validation['errors'], 'errors_by_code': validation['errors_by_code'],
        'board_state': validation['board_state'] if valid else 'unknown',
        'boards': boxes['boards'] if valid else None,
        'food': boxes['food'] if valid else None,
        'food_observation': ('detected' if boxes['food'] else 'not_detected') if valid else 'unknown',
        'cooccurrence': ('detected' if boxes['boards'] and boxes['food'] else 'not_detected')
            if valid else 'unknown',
        'physical_contact_verified': False, 'compliance_determined': False,
        'status': 'needs_review',
    }


def gated_status(original, review, *, require_food=False):
    """Filter a candidate source frame, never promote an unreviewed/absent frame."""
    if original != 'present':
        return original
    if review.get('error') == 'frame_read_failed':
        return 'uncertain_frame_read_failed'
    if review.get('error') == 'source_frame_mismatch':
        return 'uncertain_source_mismatch'
    if not review['valid']:
        return 'uncertain_vlm_invalid'
    if not review['boards']:
        return 'uncertain_vlm_no_board'
    if require_food and not review['food']:
        return 'uncertain_vlm_no_food'
    return 'present'

import re


def clean_text(text):
    """Giữ lại khoảng trắng và dấu '-', chỉ xóa các ký tự lạ khác"""
    text = text.upper()
    # Giữ lại: số, chữ, khoảng trắng, dấu gạch ngang
    text = re.sub(r'[^A-Z0-9\s\-]', '', text)
    return text


def parse_plate(texts):
    print(f"[DEBUG] Raw OCR texts: {texts}")

    # Ghép tất cả texts thành một string để xử lý
    combined = ' '.join(texts)
    combined = clean_text(combined)
    print(f"[DEBUG] After clean: {combined}")

    # -----------------
    # 1. Tìm biển 1 dòng (Ô tô)
    # Format: XX[A-Z]{1,2}-XXXXX
    # Ví dụ: 30K1-12345, 51H-1234
    # Lưu ý: KHÔNG có dấu '-' ngay sau mã tỉnh
    # -----------------
    match = re.search(r'\b\d{2}[A-Z]{1,2}-\d{4,5}\b', combined)
    if match:
        result = match.group()
        print(f"[DEBUG] Found 1-line car plate: {result}")
        return result

    # -----------------
    # 2. Tìm biển 2 dòng
    # -----------------

    # Tìm province + series (có hoặc không có dấu '-' giữa chúng)
    # - Ô tô: 30K1, 51H (không có '-')
    # - Xe máy: 30-T1, 29-P6 (có '-')
    prov_series_match = re.search(r'\b\d{2}(?:-?[A-Z]{1,2}[A-Z0-9]?)?', combined)
    province_series = None
    if prov_series_match:
        province_series = prov_series_match.group()
        # Đảm bảo ít nhất có tỉnh + 1 ký tự series
        if len(province_series) < 3:
            province_series = None

    # Tìm numbers (4-5 chữ số)
    numbers_match = re.search(r'\b\d{4,5}\b', combined)
    numbers = numbers_match.group() if numbers_match else None

    print(f"[DEBUG] province_series: {province_series}, numbers: {numbers}")

    if province_series and numbers:
        # Nếu có dấu '-' → xe máy
        if '-' in province_series:
            result = f"{province_series} {numbers}"
            print(f"[DEBUG] Found motorbike plate: {result}")
            return result
        else:
            # Ô tô: thêm dấu '-' giữa series và numbers
            result = f"{province_series}-{numbers}"
            print(f"[DEBUG] Found car plate (2-line): {result}")
            return result

    # -----------------
    # 3. Fallback
    # -----------------
    print(f"[DEBUG] No plate found, returning None")
    return None

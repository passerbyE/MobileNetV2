import os

from PIL import Image


def resize_and_convert_image(input_path, output_path, size=128):
    """
    開啟圖片、調整尺寸為 128x128，並轉存為 JPG 格式。
    """
    try:
        with Image.open(input_path) as img:
            # 若圖片模式非 RGB，則轉換成 RGB 模式
            if img.mode != "RGB":
                img = img.convert("RGB")

            # 調整圖片尺寸為 128x128
            img = img.resize((size, size), Image.LANCZOS)

            img.save(output_path, "JPEG")
            print(f"已轉換：{input_path} -> {output_path}")
    except Exception as e:
        print(f"處理 {input_path} 時發生錯誤：{e}")


def process_directory(root_dir, size=128):
    """
    遞迴處理資料夾中所有圖片檔案。
    """
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for file in filenames:
            if file.lower().endswith(
                (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")
            ):
                input_file = os.path.join(dirpath, file)
                file_base, _ = os.path.splitext(file)
                output_file = os.path.join(dirpath, file_base + ".jpg")
                resize_and_convert_image(input_file, output_file, size)


if __name__ == "__main__":
    folder_path = r"C:\Users\info115\Desktop\version\version3\test"
    process_directory(folder_path)

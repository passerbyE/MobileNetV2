import os
import random
import shutil
import sys


def move_random_files(src_folder, dst_folder, percentage=0.2):
    """
    從來源資料夾中，每個子資料夾隨機選取一定比例的檔案，
    並剪下（move）到目的資料夾中，目的資料夾會建立與來源相同的結構。
    """
    for root, dirs, files in os.walk(src_folder):
        if files:
            sample_count = max(1, int(len(files) * percentage))
            selected_files = random.sample(files, sample_count)
            rel_path = os.path.relpath(root, src_folder)
            dest_subfolder = os.path.join(dst_folder, rel_path)
            if not os.path.exists(dest_subfolder):
                os.makedirs(dest_subfolder)
            for file in selected_files:
                src_file = os.path.join(root, file)
                dst_file = os.path.join(dest_subfolder, file)
                shutil.move(src_file, dst_file)
                print(f"剪下檔案: {src_file} 到 {dst_file}")


def main():
    if len(sys.argv) < 3:
        print(
            "使用方式: python trainsfrom.py <來源資料夾> <目的資料夾> [比例(預設0.2)]"
        )
        sys.exit(1)

    src_folder = sys.argv[1]
    dst_folder = sys.argv[2]
    if len(sys.argv) >= 4:
        percentage = float(sys.argv[3])
    else:
        percentage = 0.2

    move_random_files(src_folder, dst_folder, percentage)
    print("隨機剪下完成！")


if __name__ == "__main__":
    main()

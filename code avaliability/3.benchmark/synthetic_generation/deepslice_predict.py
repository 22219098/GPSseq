from DeepSlice import DSModel
import os


def process_folders(base_folder, output_folder):
    model = DSModel("mouse")
    for root, dirs, files in os.walk(base_folder):
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.tif'))]
        if image_files:
            model.predict(root, ensemble=True, section_numbers=False)
            relative_path = os.path.relpath(root, base_folder)
            save_path = os.path.join(output_folder, relative_path)
            os.makedirs(save_path, exist_ok=True)
            model.save_predictions(os.path.join(save_path, 'MyResults.json'))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("images")
    p.add_argument("output")
    a = p.parse_args()
    process_folders(a.images, a.output)

from modules.pipeline import process_tif_to_shapefile

# program utama
# ==================== CONTOH PENGGUNAAN ====================

if __name__ == "__main__":
    # Konfigurasi
    input_folder = r"input_tif"              # Folder berisi file TIF asli
    model_path = r"model_dir/palmCounting-model.onnx"    # Path ke model YOLO
    yaml_path = r"model_dir/data.yaml"      # Path ke data.yaml
    output_shp_path = "./output/hasil_deteksi.shp"  # Output shapefile
    
    # Parameter tiling
    tile_width = 640
    tile_height = 640
    
    # Parameter deteksi
    min_distance = 3  # Jarak minimum untuk filtering (dalam unit CRS, misal: meter)
    
    # Jalankan proses lengkap
    process_tif_to_shapefile(
        input_folder=input_folder,
        model_path=model_path,
        yaml_path=yaml_path,
        output_shp_path=output_shp_path,
        tile_width=640,
        tile_height=640,
        min_distance=3.0,
        conf_threshold=0.3,   # ← Atur confidence threshold (0.0 - 1.0)
        nms_threshold=0.3     # ← Atur NMS threshold (0.0 - 1.0)
    )

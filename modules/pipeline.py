import os
import shutil
import tempfile
from modules.tiling import process_tiling
from modules.detection import process_detection

# pipeline utama untuk memproses file TIF menjadi shapefile
# ==================== FUNGSI UTAMA ====================

def process_tif_to_shapefile(input_folder, model_path, yaml_path, output_shp_path, 
                              tile_width=640, tile_height=640, min_distance=1.0, 
                              gsd_x=None, gsd_y=None,
                              conf_threshold=0.25, nms_threshold=0.4):
    """
    Proses lengkap dari tiling hingga deteksi YOLO dan menghasilkan shapefile
    
    Parameters:
    - input_folder: Folder berisi file TIF asli
    - model_path: Path ke model YOLO ONNX
    - yaml_path: Path ke file data.yaml
    - output_shp_path: Path output shapefile
    - tile_width: Lebar tile (default: 640)
    - tile_height: Tinggi tile (default: 640)
    - min_distance: Jarak minimum untuk filtering overlap (dalam unit CRS)
    - gsd_x: Ground Sample Distance X (opsional, auto-detect jika None)
    - gsd_y: Ground Sample Distance Y (opsional, auto-detect jika None)
    """
    
    # Buat folder temporary
    temp_dir = tempfile.mkdtemp(prefix="tiles_temp_")
    print(f"\n{'='*60}")
    print(f"📂 Folder temporary: {temp_dir}")
    print(f"{'='*60}\n")
    
    try:
        # STEP 1: Tiling
        print("="*60)
        print("🔷 STEP 1: PROSES TILING")
        print("="*60)
        process_tiling(input_folder, temp_dir, tile_width, tile_height)
        
        # STEP 2: Deteksi YOLO
        print("\n" + "="*60)
        print("🔷 STEP 2: PROSES DETEKSI YOLO")
        print("="*60)
        process_detection(temp_dir, model_path, yaml_path, output_shp_path, 
                     min_distance, gsd_x, gsd_y,
                     conf_threshold, nms_threshold) 
        
        print("\n" + "="*60)
        print("✅ PROSES SELESAI!")
        print("="*60)
        
    finally:
        # Hapus folder temporary
        print(f"\n🗑️  Menghapus folder temporary...")
        shutil.rmtree(temp_dir)
        print("✅ Folder temporary berhasil dihapus!")

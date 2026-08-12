import os
import math
from PIL import Image
import tifffile as tiff
import rasterio
import numpy as np
from tqdm import tqdm

# proses tiling untuk setiap file TIF dalam folder input
# ==================== FUNGSI TILING ====================

def tile_image_with_overlap(input_path, output_folder, tile_width, tile_height):
    image = tiff.imread(input_path)
    img = Image.fromarray(image)
    
    img_width, img_height = img.size
    
    # Hitung jumlah tiles yang dibutuhkan
    num_tiles_x = math.ceil(img_width / tile_width)
    num_tiles_y = math.ceil(img_height / tile_height)
    
    # Hitung overlap yang dibutuhkan
    if num_tiles_x > 1:
        overlap_x = math.ceil((num_tiles_x * tile_width - img_width) / (num_tiles_x - 1))
    else:
        overlap_x = 0
    
    if num_tiles_y > 1:
        overlap_y = math.ceil((num_tiles_y * tile_height - img_height) / (num_tiles_y - 1))
    else:
        overlap_y = 0
    
    total_tiles = num_tiles_x * num_tiles_y
    
    count = 0
    step_x = tile_width - overlap_x
    step_y = tile_height - overlap_y

    with tqdm(total=total_tiles, desc=f"Tiling {os.path.basename(input_path)}", unit="tile") as pbar:
        for i in range(num_tiles_x):
            for j in range(num_tiles_y):
                # Hitung posisi tile
                left = i * step_x
                upper = j * step_y
                
                # Pastikan tile terakhir tidak melebihi batas gambar
                if i == num_tiles_x - 1:
                    left = img_width - tile_width
                if j == num_tiles_y - 1:
                    upper = img_height - tile_height
                
                right = left + tile_width
                lower = upper + tile_height
                
                # Crop tile
                tile = img.crop((left, upper, right, lower))
                
                # Pastikan dimensi tile sesuai
                if tile.size != (tile_width, tile_height):
                    padded_tile = Image.new(img.mode, (tile_width, tile_height), 0)
                    padded_tile.paste(tile, (0, 0))
                    tile = padded_tile
                
                tile_filename = os.path.join(output_folder, f"tile_{count}.tif")
                
                # Simpan sebagai GeoTIFF dengan georeferencing
                with rasterio.open(input_path) as src:
                    # Hitung transform untuk tile ini
                    tile_transform = rasterio.transform.from_bounds(
                        src.bounds.left + left * src.transform[0],
                        src.bounds.top - lower * abs(src.transform[4]),
                        src.bounds.left + right * src.transform[0],
                        src.bounds.top - upper * abs(src.transform[4]),
                        tile_width,
                        tile_height
                    )
                    
                    # Simpan tile sebagai GeoTIFF
                    with rasterio.open(
                        tile_filename,
                        'w',
                        driver='GTiff',
                        height=tile_height,
                        width=tile_width,
                        count=src.count,
                        dtype=src.dtypes[0],
                        crs=src.crs,
                        transform=tile_transform
                    ) as dst:
                        tile_array = np.array(tile)
                        if len(tile_array.shape) == 2:
                            dst.write(tile_array, 1)
                        else:
                            for band in range(src.count):
                                dst.write(tile_array[:, :, band], band + 1)
                
                count += 1
                pbar.update(1)

def process_tiling(input_folder, output_folder, tile_width, tile_height):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    tif_files = [f for f in os.listdir(input_folder) 
                 if f.endswith(".tif") or f.endswith(".tiff")]
    
    if not tif_files:
        print("❌ Tidak ada file TIF ditemukan di folder input!")
        return
    
    print(f"\n📁 Ditemukan {len(tif_files)} file TIF untuk diproses")
    print("="*60)
    
    for filename in tif_files:
        input_path = os.path.join(input_folder, filename)
        
        file_output_folder = os.path.join(output_folder, os.path.splitext(filename)[0])
        if not os.path.exists(file_output_folder):
            os.makedirs(file_output_folder)
        
        tile_image_with_overlap(input_path, file_output_folder, tile_width, tile_height)
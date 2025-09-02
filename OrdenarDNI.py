import os
import argparse
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image
from docx import Document
from docx.shared import Inches, Mm, Pt
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from io import BytesIO
import fitz  # PyMuPDF
import tempfile

SUPPORTED_EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.pdf')


def get_script_dir() -> str:
    try:
        return os.path.dirname(os.path.abspath(__file__)) or os.getcwd()
    except NameError:
        return os.getcwd()


def find_images_in_dir(directory: str) -> List[str]:
    files = []
    for fname in sorted(os.listdir(directory)):
        if fname.lower().endswith(SUPPORTED_EXTS):
            files.append(os.path.join(directory, fname))
    return files


def extract_images_from_pdf(pdf_path: str) -> List[str]:
    """Extrae imágenes de un archivo PDF y devuelve las rutas a las imágenes temporales"""
    temp_images = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Crear archivo temporal
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
                    temp_file.write(image_bytes)
                    temp_images.append(temp_file.name)
        
        doc.close()
    except Exception as e:
        print(f"Error al extraer imágenes del PDF: {e}")
    
    return temp_images


def create_foreground_mask(img_bgr: np.ndarray, white_tol_val: int = 200, sat_thresh: int = 40) -> np.ndarray:
    """Crea una máscara del primer plano intentando eliminar fondo blanco.
    Usa HSV para eliminar blancos/desaturados brillantes y combina con un
    umbral por luminosidad como respaldo.
    Devuelve máscara binaria uint8 (0/255) del primer plano.
    """
    # Convertir a HSV
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Mascara: píxeles con valor alto (cercanos a blanco) y baja saturación -> probable fondo
    bg_mask1 = (v >= white_tol_val) & (s <= sat_thresh)

    # Como respaldo, también evaluamos en espacio RGB: blancos cerca de 255
    b, g, r = cv2.split(img_bgr)
    bg_mask2 = (r >= white_tol_val) & (g >= white_tol_val) & (b >= white_tol_val)

    bg_mask = (bg_mask1 | bg_mask2).astype(np.uint8) * 255

    # Invertir para obtener primer plano aproximado
    fg_mask = cv2.bitwise_not(bg_mask)

    # Limpieza morfológica: cerrar para unir regiones y abrir para quitar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Suavizar bordes para que el alpha quede más natural
    fg_mask = cv2.GaussianBlur(fg_mask, (7,7), 0)

    # Binarizar otra vez
    _, fg_mask = cv2.threshold(fg_mask, 10, 255, cv2.THRESH_BINARY)

    return fg_mask


def find_top_components(fg_mask: np.ndarray, top_n: int = 2, min_area: int = 1000) -> List[Tuple[int,int,int,int,int]]:
    """Encuentra componentes conectados y devuelve los 'top_n' por área.
    Devuelve lista de tuplas (label, x, y, w, h)
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)

    comps = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area >= min_area:
            comps.append((label, x, y, w, h, area))

    # ordenar por área descendente
    comps = sorted(comps, key=lambda x: x[5], reverse=True)
    # devolver hasta top_n
    top = [(c[0], c[1], c[2], c[3], c[4]) for c in comps[:top_n]]
    return top


def crop_object_with_alpha(img_bgr: np.ndarray, labels: np.ndarray, label_id: int, pad: int = 8) -> Image.Image:
    """Recorta el bounding box del componente label_id y devuelve un PIL.Image RGBA
    con el canal alpha tomado de la máscara del componente. Aplica un pequeño blur
    al alpha para suavizar bordes.
    """
    # stats para el label: encontrar bounding box del propio label
    mask_comp = (labels == label_id).astype(np.uint8) * 255
    ys, xs = np.where(mask_comp > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Componente vacía")
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()

    # aplicar padding, sin salirse de la imagen
    h, w = mask_comp.shape
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w-1, x1 + pad)
    y1 = min(h-1, y1 + pad)

    # crop del BGR y de la máscara
    crop_bgr = img_bgr[y0:y1+1, x0:x1+1]
    crop_mask = mask_comp[y0:y1+1, x0:x1+1]

    # suavizar alpha
    crop_mask = cv2.GaussianBlur(crop_mask, (5,5), 0)

    # Crear RGBA
    b, g, r = cv2.split(crop_bgr)
    rgba = cv2.merge((r, g, b, crop_mask))  # PIL usa RGBA
    pil = Image.fromarray(rgba, mode="RGBA")
    return pil


def paste_center_on_canvas(obj_img: Image.Image, canvas_size: Tuple[int,int]) -> Image.Image:
    """Redimensiona el objeto para que quepa en canvas_size manteniendo aspect ratio,
    y lo pega centrado sobre un fondo transparente del tamaño canvas_size.
    """
    canvas_w, canvas_h = canvas_size
    obj_w, obj_h = obj_img.size

    # Escalar manteniendo aspecto para que encaje dentro de canvas (leaving some margin)
    max_w = canvas_w
    max_h = canvas_h
    scale = min(max_w / obj_w, max_h / obj_h, 1.0)  # si obj > canvas, escala down; si es menor, lo dejamos (o podríamos escalar up)

    new_w = int(obj_w * scale)
    new_h = int(obj_h * scale)

    # redimensionar con Lanczos para calidad
    obj_resized = obj_img.resize((new_w, new_h), resample=Image.LANCZOS)

    # crear canvas y pegar centrado
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0,0,0,0))
    x = (canvas_w - new_w) // 2
    y = (canvas_h - new_h) // 2
    canvas.paste(obj_resized, (x, y), mask=obj_resized)
    return canvas


def crop_transparency(img: Image.Image) -> Image.Image:
    """Recorta los bordes transparentes de una imagen"""
    # Convertir a RGBA si no lo es
    if img.mode != 'RGBA':
        img = img.convert('RGBA')
    
    # Obtener el bounding box de los píxeles no transparentes
    bbox = img.getbbox()
    
    if bbox:
        img = img.crop(bbox)
    
    return img


def process_image_file(image_path: str, output_base_dir: str, export_size: Tuple[int,int], top_n: int = 2, min_area: int = 1000) -> List[str]:
    print(f"Procesando: {image_path}")
    
    # Verificar si es un PDF
    if image_path.lower().endswith('.pdf'):
        # Extraer imágenes del PDF
        temp_images = extract_images_from_pdf(image_path)
        if not temp_images:
            print(f"  ERROR: no se pudieron extraer imágenes del PDF {image_path}")
            return []
        
        # Procesar cada imagen extraída del PDF
        all_processed = []
        for temp_img_path in temp_images:
            try:
                processed = process_image_file(temp_img_path, output_base_dir, export_size, top_n, min_area)
                all_processed.extend(processed)
            finally:
                # Eliminar archivo temporal
                try:
                    os.unlink(temp_img_path)
                except:
                    pass
        
        return all_processed
    
    # Procesamiento normal para imágenes
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"  ERROR: no pude leer {image_path}")
        return []

    fg_mask = create_foreground_mask(img_bgr)

    num_labels, labels = cv2.connectedComponents(fg_mask)
    top_comps = find_top_components(fg_mask, top_n=top_n, min_area=min_area)

    if not top_comps:
        print("  No se encontraron objetos grandes en la imagen. Intente bajar min_area o revisar la imagen.")
        return []

    # Carpeta de salida específica para la imagen
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(output_base_dir, base_name)
    os.makedirs(out_dir, exist_ok=True)

    saved = []
    for idx, comp in enumerate(top_comps, start=1):
        label_id, x, y, w, h = comp
        try:
            obj_img = crop_object_with_alpha(img_bgr, labels, label_id)
        except Exception as e:
            print(f"  Error al recortar componente {label_id}: {e}")
            continue

        canvas = paste_center_on_canvas(obj_img, export_size)
        
        # Recortar transparencia antes de guardar
        canvas = crop_transparency(canvas)
        
        out_name = f"{base_name}_obj{idx}.png"
        out_path = os.path.join(out_dir, out_name)
        canvas.save(out_path, format="PNG")
        saved.append(out_path)
        print(f"  Guardado: {out_path}")

    # Si se encontraron menos objetos de los solicitados, avisar
    if len(saved) < top_n:
        print(f"  Aviso: se guardaron {len(saved)} objetos (menor que top_n={top_n}).")
    
    return saved


def create_word_document(image_paths: List[str], output_path: str):
    """Crea un documento Word A3 horizontal con las imágenes organizadas en una cuadrícula 3x4,
    con 2 imágenes por celda (una debajo de la otra sin espacio)"""
    # Crear documento
    doc = Document()
    
    # Configurar página A3 horizontal
    section = doc.sections[0]
    section.page_height = Mm(297)  # A3 width (ahora es height porque está en horizontal)
    section.page_width = Mm(420)   # A3 height (ahora es width porque está en horizontal)
    section.orientation = WD_ORIENT.LANDSCAPE
    
    # Márgenes más pequeños para aprovechar espacio
    section.top_margin = Mm(10)
    section.bottom_margin = Mm(10)
    section.left_margin = Mm(10)
    section.right_margin = Mm(10)
    
    # Crear tabla 3x4 (filas x columnas)
    table = doc.add_table(rows=3, cols=4)
    table.autofit = False
    
    # Configurar tamaño de celdas
    cell_width = Mm(100)  # (420mm - 20mm márgenes) / 4 columnas
    cell_height = Mm(92)  # (297mm - 20mm márgenes) / 3 filas
    
    for row in table.rows:
        row.height = cell_height
        for cell in row.cells:
            cell.width = cell_width
    
    # Insertar imágenes en la tabla (2 por celda, verticalmente sin espacio)
    img_idx = 0
    for row_idx, row in enumerate(table.rows):
        for col_idx, cell in enumerate(row.cells):
            # Limpiar la celda
            cell.text = ""
            
            # Crear párrafos separados para cada imagen (una debajo de la otra)
            if img_idx < len(image_paths):
                # Primera imagen
                paragraph1 = cell.paragraphs[0]
                paragraph1.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph1.paragraph_format.space_before = Pt(0)
                paragraph1.paragraph_format.space_after = Pt(0)
                
                # Recortar transparencia antes de insertar
                img1 = Image.open(image_paths[img_idx])
                img1 = crop_transparency(img1)
                
                # Guardar en buffer para insertar
                img_buffer1 = BytesIO()
                img1.save(img_buffer1, format='PNG')
                img_buffer1.seek(0)
                
                run1 = paragraph1.add_run()
                run1.add_picture(img_buffer1, width=Mm(45))
                img_idx += 1
                
                # Segunda imagen (nuevo párrafo)
                if img_idx < len(image_paths):
                    paragraph2 = cell.add_paragraph()
                    paragraph2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    paragraph2.paragraph_format.space_before = Pt(0)
                    paragraph2.paragraph_format.space_after = Pt(0)
                    
                    # Recortar transparencia antes de insertar
                    img2 = Image.open(image_paths[img_idx])
                    img2 = crop_transparency(img2)
                    
                    # Guardar en buffer para insertar
                    img_buffer2 = BytesIO()
                    img2.save(img_buffer2, format='PNG')
                    img_buffer2.seek(0)
                    
                    run2 = paragraph2.add_run()
                    run2.add_picture(img_buffer2, width=Mm(45))
                    img_idx += 1
    
    # Guardar documento
    doc.save(output_path)
    print(f"Documento Word A3 horizontal creado: {output_path}")
    print(f"Total de imágenes incluidas: {min(img_idx, len(image_paths))} de {len(image_paths)}")


def create_pdf_document(image_paths: List[str], output_path: str):
    """Crea un documento PDF A3 horizontal con las imágenes organizadas en una cuadrícula 3x4,
    con 2 imágenes por celda (una debajo de la otra sin espacio)"""
    # Crear documento PDF
    doc = fitz.open()
    
    # Añadir página A3 horizontal (ancho: 420mm, alto: 297mm)
    rect = fitz.Rect(0, 0, 420*2.83465, 297*2.83465)  # Convertir mm a puntos (1mm = 2.83465 puntos)
    page = doc.new_page(width=rect.width, height=rect.height)
    
    # Márgenes (10mm en puntos)
    margin = 10 * 2.83465
    
    # Tamaño de celda (ancho y alto en puntos)
    cell_width = (rect.width - 2*margin) / 4
    cell_height = (rect.height - 2*margin) / 3
    
    # Tamaño máximo de imagen (45mm en puntos)
    img_width = 45 * 2.83465
    
    # Insertar imágenes en la cuadrícula
    img_idx = 0
    for row in range(3):
        for col in range(4):
            if img_idx >= len(image_paths):
                break
                
            # Calcular posición de la celda
            x0 = margin + col * cell_width
            y0 = margin + row * cell_height
            
            # Primera imagen en la celda
            if img_idx < len(image_paths):
                img_path = image_paths[img_idx]
                img = Image.open(img_path)
                img = crop_transparency(img)
                
                # Calcular escala manteniendo aspecto
                scale = img_width / img.size[0]
                img_height = img.size[1] * scale
                
                # Centrar horizontalmente en la celda
                x_pos = x0 + (cell_width - img_width) / 2
                
                # Posición vertical (parte superior de la celda)
                y_pos = y0 + (cell_height/2 - img_height) / 2
                
                # Guardar imagen temporalmente
                temp_path = f"temp_{img_idx}.png"
                img.save(temp_path, "PNG")
                
                # Insertar imagen en el PDF
                page.insert_image(
                    fitz.Rect(x_pos, y_pos, x_pos + img_width, y_pos + img_height),
                    filename=temp_path
                )
                os.remove(temp_path)
                img_idx += 1
                
            # Segunda imagen en la celda
            if img_idx < len(image_paths):
                img_path = image_paths[img_idx]
                img = Image.open(img_path)
                img = crop_transparency(img)
                
                # Calcular escala manteniendo aspecto
                scale = img_width / img.size[0]
                img_height = img.size[1] * scale
                
                # Centrar horizontalmente en la celda
                x_pos = x0 + (cell_width - img_width) / 2
                
                # Posición vertical (parte inferior de la celda)
                y_pos = y0 + cell_height/2 + (cell_height/2 - img_height) / 2
                
                # Guardar imagen temporalmente
                temp_path = f"temp_{img_idx}.png"
                img.save(temp_path, "PNG")
                
                # Insertar imagen en el PDF
                page.insert_image(
                    fitz.Rect(x_pos, y_pos, x_pos + img_width, y_pos + img_height),
                    filename=temp_path
                )
                os.remove(temp_path)
                img_idx += 1
    
    # Guardar documento
    doc.save(output_path)
    doc.close()
    print(f"Documento PDF A3 horizontal creado: {output_path}")
    print(f"Total de imágenes incluidas: {min(img_idx, len(image_paths))} de {len(image_paths)}")


def parse_export_size(size_str: str) -> Tuple[int,int]:
    try:
        w, h = size_str.lower().split('x')
        return int(w), int(h)
    except Exception:
        raise argparse.ArgumentTypeError("Formato de export_size inválido. Use WIDTHxHEIGHT, por ejemplo 1024x1024")


def main():
    parser = argparse.ArgumentParser(description="Quitar fondo, separar objetos y exportar con tamaño fijo, luego crear documento A3 horizontal con cuadrícula 3x4")
    parser.add_argument("--input_image", help="Ruta a la imagen (opcional). Si no se indica, procesa todas las imágenes en el directorio del script).")
    parser.add_argument("--output_folder", default=None, help="Carpeta base de salida. Por defecto: ./salida_objetos en el directorio del script")
    parser.add_argument("--export_size", default="512x512", help="Tamaño de exportación WxH en píxeles, ejemplo: 512x512")
    parser.add_argument("--top_n", type=int, default=2, help="Cantidad de objetos a extraer (por defecto 2)")
    parser.add_argument("--min_area", type=int, default=2000, help="Área mínima en píxeles para considerar un componente (evita ruido)")
    parser.add_argument("--white_tol", type=int, default=200, help="Valor mínimo V (HSV) para considerarlo blanco en la detección de fondo")
    parser.add_argument("--output", default="output", help="Nombre base del archivo de salida (sin extensión)")
    parser.add_argument("--format", choices=["docx", "pdf"], default="docx", help="Formato de documento de salida (docx o pdf)")
    args = parser.parse_args()

    script_dir = get_script_dir()
    output_base = args.output_folder if args.output_folder else os.path.join(script_dir, "salida_objetos")
    export_size = parse_export_size(args.export_size)

    images_to_process = [args.input_image] if args.input_image else find_images_in_dir(script_dir)
    if not images_to_process:
        print("No se encontraron imágenes en el directorio del script. Coloque archivos con extensiones jpg/jpeg/png/tif/tiff/bmp/pdf o use --input_image.")
        return

    # Procesar todas las imágenes y recopilar rutas de imágenes resultantes
    all_processed_images = []
    for img_path in images_to_process:
        processed_images = process_image_file(img_path, output_base, export_size, top_n=args.top_n, min_area=args.min_area)
        all_processed_images.extend(processed_images)

    # Crear documento con las imágenes procesadas
    if all_processed_images:
        output_path = os.path.join(script_dir, f"{args.output}.{args.format}")
        if args.format == "docx":
            create_word_document(all_processed_images, output_path)
        else:
            create_pdf_document(all_processed_images, output_path)
    else:
        print("No se procesaron imágenes. No se creará documento.")


if __name__ == '__main__':
    main()
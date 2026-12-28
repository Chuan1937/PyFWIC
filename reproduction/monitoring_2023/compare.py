"""Local visual comparison, using a user-supplied publisher PDF."""
from pathlib import Path
import argparse
import fitz


def compare(pdf,layer,marm,out):
    with fitz.open(pdf) as source, fitz.open() as doc:
        if len(source)<15 or '13363' not in source[0].get_text():
            raise ValueError('Expected the Mardan et al. 2023 publisher PDF, DOI ending 13363')
        n=2
        for page in list(source)[5:15]:
            images=sorted((page.get_image_rects(im)[0].y0, im[0])
                          for im in page.get_images() if im[3]>100)
            for _,xref in images:
                path=(layer if n<9 else marm)/f'Fig{n:02}.png'
                sheet=doc.new_page(width=1200,height=790)
                for x,label in [(20,'Mardan et al. (2023)   |   DOI 10.1111/1365-2478.13363'),
                                (620,'PyFWIC   |   computed')]:
                    sheet.insert_text((x,28),f'Fig. {n}     {label}',fontsize=13)
                    blob=source.extract_image(xref)['image'] if x==20 else path.read_bytes()
                    sheet.insert_image(fitz.Rect(x,46,x+560,770),stream=blob)
                n+=1
        if n!=15:
            raise ValueError('Unexpected source PDF layout')
        doc.save(out,deflate=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('pdf','layer','marm','out'):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    compare(a.pdf,a.layer,a.marm,a.out)

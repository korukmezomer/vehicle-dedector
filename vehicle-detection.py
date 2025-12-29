from __future__ import print_function
import sys
import cv2
import numpy as np
import traceback

import darknet.python.darknet as dn

from src.label 				import Label, lwrite
from os.path 				import splitext, basename, isdir
from os 					import makedirs
from src.utils 				import crop_region, image_files_from_folder
from darknet.python.darknet import detect


if __name__ == '__main__':

	try:
	
		input_dir  = sys.argv[1]
		output_dir = sys.argv[2]

		# Threshold düşürüldü (fotoğraflardan daha iyi araç tespiti için)
		vehicle_threshold = .3

		vehicle_weights = 'data/vehicle-detector/yolo-voc.weights'
		vehicle_netcfg  = 'data/vehicle-detector/yolo-voc.cfg'
		vehicle_dataset = 'data/vehicle-detector/voc.data'

		# Python 3 için bytes'a çevir
		vehicle_net  = dn.load_net(vehicle_netcfg.encode('utf-8'), vehicle_weights.encode('utf-8'), 0)
		vehicle_meta = dn.load_meta(vehicle_dataset.encode('utf-8'))

		imgs_paths = image_files_from_folder(input_dir)
		imgs_paths.sort()

		if not isdir(output_dir):
			makedirs(output_dir)

		print('Searching for vehicles using YOLO...')

		for i,img_path in enumerate(imgs_paths):

			print('\tScanning %s' % img_path)

			bname = basename(splitext(img_path)[0])

			# Python 3 için path'i bytes'a çevir
			R,_ = detect(vehicle_net, vehicle_meta, img_path.encode('utf-8'), thresh=vehicle_threshold)

			# Debug: Tüm tespit edilen nesneleri göster
			if len(R) > 0:
				all_classes = []
				for r in R:
					cls = r[0]
					if isinstance(cls, bytes):
						all_classes.append(cls.decode('utf-8'))
					else:
						all_classes.append(cls)
				print('\t\tTüm tespitler: {}'.format(all_classes))

			# Filtrele: car veya bus olanları al (bytes veya string olabilir)
			R_filtered = []
			for r in R:
				cls = r[0]
				if isinstance(cls, bytes):
					cls_str = cls.decode('utf-8')
				else:
					cls_str = cls
				if cls_str in ['car', 'bus']:
					R_filtered.append(r)
			R = R_filtered

			print('\t\t%d cars found' % len(R))

			if len(R):

				Iorig = cv2.imread(img_path)
				WH = np.array(Iorig.shape[1::-1],dtype=float)
				Lcars = []

				# Görüntü okunamazsa hata mesajı yazdır
				if Iorig is None:
					print(f'Error: Görüntü okunamadı: {img_path}')
					continue

				for i,r in enumerate(R):

					cx,cy,w,h = (np.array(r[2])/np.concatenate( (WH,WH) )).tolist()
					tl = np.array([cx - w/2., cy - h/2.])
					br = np.array([cx + w/2., cy + h/2.])
					label = Label(0,tl,br)
					Icar = crop_region(Iorig,label)

					Lcars.append(label)

					cv2.imwrite('%s/%s_%dcar.png' % (output_dir,bname,i),Icar)

				lwrite('%s/%s_cars.txt' % (output_dir,bname),Lcars)

	except:
		traceback.print_exc()
		sys.exit(1)

	sys.exit(0)

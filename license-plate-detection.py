from __future__ import print_function
import sys
import cv2
import traceback

from glob import glob
from os.path import splitext, basename

from src.utils import im2single
from src.keras_utils import load_model, detect_lp
from src.label import Shape, writeShapes


if __name__ == '__main__':
	try:
		input_dir = sys.argv[1]
		output_dir = input_dir

		# Fotoğraflarda daha kolay plaka yakalamak için eşik düşürüldü
		lp_threshold = 0.3

		wpod_net_path = sys.argv[2]
		wpod_net = load_model(wpod_net_path)

		imgs_paths = glob('%s/*car.png' % input_dir)

		print('Searching for license plates using WPOD-NET')

		for img_path in imgs_paths:
			print('\tProcessing %s' % img_path)
			bname = splitext(basename(img_path))[0]

			Ivehicle = cv2.imread(img_path)
			if Ivehicle is None:
				print('\t\tWARNING: car image okunamadı: %s' % img_path)
				continue

			ratio = float(max(Ivehicle.shape[:2])) / min(Ivehicle.shape[:2])
			side = int(ratio * 288.)
			bound_dim = min(side + (side % (2**4)), 608)
			print("\t\tBound dim: %d, ratio: %f" % (bound_dim, ratio))

			Llp, LlpImgs, _ = detect_lp(
				wpod_net,
				im2single(Ivehicle),
				bound_dim,
				2**4,
				(240, 80),
				lp_threshold,
			)

			if not LlpImgs:
				continue

			Ilp = LlpImgs[0]
			Ilp = cv2.cvtColor(Ilp, cv2.COLOR_BGR2GRAY)
			Ilp = cv2.cvtColor(Ilp, cv2.COLOR_GRAY2BGR)

			s = Shape(Llp[0].pts)
			cv2.imwrite('%s/%s_lp.png' % (output_dir, bname), Ilp * 255.)
			writeShapes('%s/%s_lp.txt' % (output_dir, bname), [s])

	except:
		traceback.print_exc()
		sys.exit(1)

	sys.exit(0)

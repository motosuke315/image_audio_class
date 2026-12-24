import cv2
import sys
from google.colab.patches import cv2_imshow
from IPython.display import Image, display, update_display
import time
import numpy as np
import matplotlib.pyplot as plt

##############################################
# 本来であれば、cv2.imshow(srcMat)やcv2_imshow(srcMat)を利用するが、
# Colaboratoryだと不便のため、授業用自作関数によって対応。
##############################################
def imshow(img, name):
  '''画像を Notebook 上にインラインで表示する。
  '''
  img = cv2.imencode('.png', img)[1]
  update_display(Image(img), display_id=name)

def named_show(name):
  '''画像を Notebook 上にインラインで表示する。
  '''
  display(None, display_id=name)
##############################################


# ===== 第4節 sample1_show：画像の表示 =====
def show_image(file_path, is_color=1, window_name="src"):
  srcMat = cv2.imread(file_path, is_color) # 画像を読み込み、配列にする

  # 画像が正常にオープンできたか確認
  if srcMat is None:
    print("Not load image：画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1) # Exit with success

  srcMat = cv2.resize(srcMat,(500,500))

  named_show(window_name)  # 画像を表示する枠を作成(授業用自作関数)
  imshow(srcMat, window_name) # 画像を表示(授業用自作関数)

  #配列の次元によって、場合分けをする。
  if len(srcMat.shape) == 2: #チャンネル方向への次元がないため、２次元
    height = srcMat.shape[0]
    width = srcMat.shape[1]
    #height, width = srcMat.shape[:2]　でも可

    print(f"画像横幅：{width}, 画像縦幅:{height}")
    print(f"画像色チャンネル：1")
  else: #チャンネル方向への次元がないため、カラー画像は３次元
    height = srcMat.shape[0]
    width = srcMat.shape[1]
    channels = srcMat.shape[2] ##３次元の場合取得可能。
    #height, width, channel = srcMat.shape[:3]　でも可

    print(f"画像横幅：{width}, 画像縦幅:{height}")
    print(f"画像色チャンネル　３はカラー、１はグレースケール：{channels}")


# ===== 第5節 sample2_trim：画像の切り出し =====
def trim_image(file_path, is_color=1, window_name="src"):
  srcMat = cv2.imread(file_path, is_color) # 画像を読み込み、配列にする

  # 画像が正常にオープンできたか確認
  if srcMat is None:
    print("Not load image：画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1) # Exit with success

  #切り出す範囲
  x = 90
  y = 50
  w = 50
  h = 50
  srcMat = srcMat[y:y+h, x:x+w,:]

  named_show(window_name)  # 画像を表示する枠を作成(授業用自作関数)
  imshow(srcMat, window_name) # 画像を表示(授業用自作関数)

  #配列の次元によって、場合分けをする。
  if len(srcMat.shape) == 2: #チャンネル方向への次元がないため、２次元
    height = srcMat.shape[0]
    width = srcMat.shape[1]
    #height, width = srcMat.shape[:2]　でも可

    print(f"画像横幅：{width}, 画像縦幅:{height}")
    print(f"画像色チャンネル：1")
  else: #チャンネル方向への次元がないため、カラー画像は３次元
    height = srcMat.shape[0]
    width = srcMat.shape[1]
    channels = srcMat.shape[2] ##３次元の場合取得可能。
    #height, width, channel = srcMat.shape[:3]　でも可

    print(f"画像横幅：{width}, 画像縦幅:{height}")
    print(f"画像色チャンネル　３はカラー、１はグレースケール：{channels}")


# ===== 第6節 sample3_split：色情報の分離・入れ替え =====
def split_image(file_path, window_name="src"):
  srcMat = cv2.imread(file_path, 1) # 画像を読み込み、配列にする

  # 画像が正常にオープンできたか確認
  if srcMat is None:
    print("Not load image：画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  named_show(window_name)  # 画像を表示する枠を作成(授業用自作関数)
  imshow(srcMat, window_name) # 画像を表示(授業用自作関数)

  color_name = ["B", "G", "R"]
  if len(srcMat.shape) == 3: # カラー画像か確認
    for i in range(0, 3):
      mono = srcMat[:, :, i]

      named_show(window_name+str(i))
      imshow(mono, window_name+str(i))
      print(color_name[i])
  else:
    print("カラー画像でないため、分離できません。")

  # チャンネルの入れ替え BGR→RGB
  RGB_Mat = srcMat[:,:,::-1]

  named_show(window_name+"RGB")
  imshow(RGB_Mat, window_name+"RGB")


# ===== 第7節 sample4_negative：ネガポジ変換 =====
def negative_image(file_path, window_name="src"):
  srcMat = cv2.imread(file_path, 1) # 画像を読み込み、配列にする

  # 画像が正常にオープンできたか確認
  if srcMat is None:
    print("Not load image：画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1) # Exit with success

  named_show(window_name)  # 画像を表示する枠を作成(授業用自作関数)
  imshow(srcMat, window_name) # 画像を表示(授業用自作関数)

  srcMat = 255 - srcMat #２５５から現在値を引き算することで、明るさの表現が逆転する。

  """
  if len(srcMat.shape) == 3: #カラー画像か確認
    for i in range(0, 3): #３つのチャンネルそれぞれに対して、各255を反転する場合。
      srcMat[:, :, i] = 255 - srcMat[:, :, i]
  else:
    print("カラー画像でないため、分離できません。")
  """
  named_show(window_name)  # 画像を表示する枠を作成(授業用自作関数)
  imshow(srcMat, window_name) # 画像を表示(授業用自作関数)

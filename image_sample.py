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


# ===== 特定色の抽出（スライドを見ずに作った版） =====
def pickcolor_image(file_path, h_min, h_max, window_name="pick"):
  srcMat = cv2.imread(file_path, 1) # カラーで読み込む
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  hsv = cv2.cvtColor(srcMat, cv2.COLOR_BGR2HSV) # BGR→HSVに変換
  lower = np.array([h_min, 150, 100]) # 色相・彩度・明度の下限
  upper = np.array([h_max, 255, 255]) # 色相・彩度・明度の上限
  mask = cv2.inRange(hsv, lower, upper) # 範囲内の画素だけ白にする
  dstMat = cv2.bitwise_and(srcMat, srcMat, mask=mask) # 範囲外を黒にする

  named_show(window_name)
  imshow(dstMat, window_name)


# ===== ヒストグラム（スライドを見ずに作った版） =====
def show_histgram(file_path, window_name="hist"):
  srcMat = cv2.imread(file_path, 1)
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  named_show(window_name)
  imshow(srcMat, window_name)

  # B・G・Rごとに、明るさ0〜255の画素数を数えてグラフにする
  for i, color in enumerate(["b", "g", "r"]):
    hist = cv2.calcHist([srcMat], [i], None, [256], [0, 256])
    plt.plot(hist, color=color, label=color.upper())
  plt.title("Histogram")
  plt.xlabel("Pixel Value (0-255)")
  plt.ylabel("Number of Pixels")
  plt.legend()
  plt.show()


# ===== ヒストグラム平坦化（スライドを見ずに作った版） =====
def histogram_equal(file_path, window_name="equal"):
  srcMat = cv2.imread(file_path, 1)
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  named_show(window_name+"_before")
  imshow(srcMat, window_name+"_before") # 元の画像

  # 色を崩さないように、明るさ(Y)だけを平坦化する
  ycc = cv2.cvtColor(srcMat, cv2.COLOR_BGR2YCrCb)
  ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
  dstMat = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)

  named_show(window_name+"_after")
  imshow(dstMat, window_name+"_after") # 平坦化した画像


# ===== フィルタ処理（スライドを見ずに作った版） =====
def filtered_image(file_path, window_name="filter"):
  srcMat = cv2.imread(file_path, 1)
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # 平滑化（ぼかし）：周りの9画素の平均をとる
  kernel_blur = np.ones((3, 3), np.float32) / 9
  # 鮮鋭化（シャープネス）
  kernel_sharpen = np.array([[ 0, -1,  0],
                             [-1,  5, -1],
                             [ 0, -1,  0]])
  # エンボス（浮き出し）加工
  kernel_emboss = np.array([[-2, -1, 0],
                            [-1,  1, 1],
                            [ 0,  1, 2]])

  print("元の画像")
  named_show(window_name+"_src")
  imshow(srcMat, window_name+"_src")

  filters = [("平滑化", "blur", kernel_blur),
             ("鮮鋭化", "sharpen", kernel_sharpen),
             ("エンボス", "emboss", kernel_emboss)]
  for title, key, kernel in filters:
    dstMat = cv2.filter2D(srcMat, -1, kernel) # フィルタをかける
    print(title)
    named_show(window_name+"_"+key)
    imshow(dstMat, window_name+"_"+key)


# ===== フィルタを用いたエッジ検出（スライドを見ずに作った版） =====
def kernel_edge_image(file_path, window_name="kernel_edge"):
  srcMat = cv2.imread(file_path, 0) # グレースケールで読み込む
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # ソーベルフィルタ：左右の明るさの差が大きい所（縦の輪郭）を取り出す
  kernel = np.array([[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]])
  dstMat = cv2.filter2D(srcMat, -1, kernel)

  named_show(window_name)
  imshow(dstMat, window_name)


# ===== OpenCV関数を用いたエッジ検出（スライドを見ずに作った版） =====
def func_edge_image(file_path, window_name="func_edge"):
  srcMat = cv2.imread(file_path, 0) # グレースケールで読み込む
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # Canny法：100より弱い輪郭は捨て、200より強い輪郭は残す
  # その間は、強い輪郭につながっているものだけ残す
  dstMat = cv2.Canny(srcMat, 100, 200)

  named_show(window_name)
  imshow(dstMat, window_name)


# ===== ハフ変換：直線の検出（スライドを見ずに作った版） =====
def Hough_image(file_path, window_name="hough"):
  srcMat = cv2.imread(file_path, 0) # グレースケールで読み込む
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # 前処理：軽くぼかして葉などの細かい模様を減らし、エッジを取り出す
  blur = cv2.GaussianBlur(srcMat, (3, 3), 0)
  edges = cv2.Canny(blur, 100, 200)
  named_show(window_name+"_edge")
  imshow(edges, window_name+"_edge")

  # 直線を探す（threshold：直線とみなす票数、minLineLength：最短の長さ、maxLineGap：つなげてよいすき間）
  lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60, minLineLength=60, maxLineGap=5)

  # 見つけた直線を緑色で描く
  dstMat = cv2.cvtColor(srcMat, cv2.COLOR_GRAY2BGR)
  count = 0
  if lines is not None:
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
      cv2.line(dstMat, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
      count += 1
  named_show(window_name+"_line")
  imshow(dstMat, window_name+"_line")
  print(f"見つかった直線：{count}本")


# ===== ハフ変換：円の検出（スライドを見ずに作った版） =====
def Circle_Hough_image(file_path, window_name="circle"):
  srcMat = cv2.imread(file_path, 1)
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # 前処理：グレースケールにして、ぼかして細かい模様を消す
  gray = cv2.cvtColor(srcMat, cv2.COLOR_BGR2GRAY)
  gray = cv2.medianBlur(gray, 9)

  # 円を探す（minDist：円の中心どうしの最短距離、minRadius・maxRadius：半径の範囲）
  circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=300,
                             param1=200, param2=40, minRadius=120, maxRadius=280)

  # 見つけた円を緑色、中心を赤色で描く
  count = 0
  if circles is not None:
    for x, y, r in circles.reshape(-1, 3):
      cv2.circle(srcMat, (int(x), int(y)), int(r), (0, 255, 0), 5)
      cv2.circle(srcMat, (int(x), int(y)), 5, (0, 0, 255), -1)
      count += 1
  dstMat = cv2.resize(srcMat, None, fx=0.4, fy=0.4) # 大きいので縮小して表示
  named_show(window_name)
  imshow(dstMat, window_name)
  print(f"見つかった円：{count}個")


# ===== テンプレートマッチング（スライドを見ずに作った版） =====
def template_matching(file_path, template_path, threshold=0.7, window_name="template"):
  srcMat = cv2.imread(file_path, 1)
  template = cv2.imread(template_path, 1)
  if srcMat is None or template is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # 見本を1画素ずつずらしながら、似ている度合い（最大1）を計算する
  gray = cv2.cvtColor(srcMat, cv2.COLOR_BGR2GRAY)
  temp = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
  h, w = temp.shape
  result = cv2.matchTemplate(gray, temp, cv2.TM_CCOEFF_NORMED)

  # 似ている順に取り出し、その周りは同じ物とみなして消す（重複をまとめる）
  count = 0
  while True:
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    if score < threshold:
      break
    cv2.rectangle(srcMat, (x, y), (x+w, y+h), (0, 0, 255), 3)
    result[max(0, y-h//2):y+h//2+1, max(0, x-w//2):x+w//2+1] = -1
    count += 1
    print(f"{count}個目：位置({x}, {y})　似ている度合い {score:.2f}")

  named_show(window_name)
  imshow(srcMat, window_name)
  print(f"しきい値{threshold}で見つかった数：{count}個")


# ===== 輪郭解析・フーリエ記述子（スライドを見ずに作った版） =====
def contours(file_path, keep=10, window_name="contours"):
  srcMat = cv2.imread(file_path, 1)
  if srcMat is None:
    print("画像がロードできません。ファイル名を確認してください。")
    sys.exit(-1)

  # 前処理：ぼかして、背景（明るい）と物体（暗い）を白黒に分ける
  gray = cv2.cvtColor(srcMat, cv2.COLOR_BGR2GRAY)
  gray = cv2.GaussianBlur(gray, (9, 9), 0)
  _, binary = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)

  # 一番外側の輪郭を取り出し、小さいゴミを除く
  found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
  found = [c for c in found if cv2.contourArea(c) > 10000]
  print(f"見つかった輪郭：{len(found)}個")
  if len(found) == 0:
    return

  restored = np.zeros((500, 500, 3), np.uint8) # 復元した形を描く黒い画像
  for i, cnt in enumerate(found):
    # 形の特徴：面積と円形度（1に近いほど丸い）
    area = cv2.contourArea(cnt)
    length = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * area / length**2
    x, y, w, h = cv2.boundingRect(cnt)
    print(f"{i}番：面積 {area:.0f}　円形度 {circularity:.2f}")
    cv2.drawContours(srcMat, [cnt], -1, (0, 255, 0), 5)
    cv2.putText(srcMat, str(i), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

  named_show(window_name)
  imshow(cv2.resize(srcMat, None, fx=0.4, fy=0.4), window_name)

  # --- ここからフーリエ記述子（一番大きい輪郭を使う） ---
  cnt = max(found, key=cv2.contourArea)
  points = cnt[:, 0, 0] + 1j * cnt[:, 0, 1] # 座標(x, y)を複素数 x+yi にする
  descriptors = np.fft.fft(points)
  if abs(descriptors[-1]) > abs(descriptors[1]): # 輪郭をたどる向きをそろえる
    descriptors = np.fft.fft(points[::-1])

  descriptors[0] = 0 # ① 位置の情報を消す
  descriptors = descriptors / np.abs(descriptors[1]) # ② 大きさをそろえる
  print("フーリエ記述子（2〜6番目の大きさ）：", np.round(np.abs(descriptors[2:7]), 4))

  # ③ 細かいギザギザ（高周波）を消す。fftの結果では、高周波は真ん中にある
  smooth = descriptors.copy()
  smooth[keep+1:-keep] = 0

  # 元に戻す：200倍に拡大し、画像の中央(250, 250)へずらす
  for desc, color, thick in [(descriptors, (255, 255, 255), 5), (smooth, (0, 0, 255), 2)]:
    p = np.fft.ifft(desc) * len(desc) * 200
    pts = np.stack([p.real + 250, p.imag + 250], axis=1).astype(np.int32)
    cv2.polylines(restored, [pts], True, color, thick)
  named_show(window_name+"_restored")
  imshow(restored, window_name+"_restored") # 白：元の輪郭　赤：滑らかにした輪郭

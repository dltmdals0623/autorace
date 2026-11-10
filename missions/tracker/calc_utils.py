import cv2

def distance(pos1, pos2):                               #좌표 거리 계산 함수
    x_valid = pos1[0] is not None and pos2[0] is not None   #pos1과 pos2의 x좌표 존재 여부
    y_valid = pos1[1] is not None and pos2[1] is not None   #pos1과 pos2의 y좌표 존재 여부

    if x_valid and y_valid:                                         #x, y좌표가 모두 존재하면
        return ((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2) ** 0.5 #피타고라스 정리로 계산한 두 점의 거리 리턴
    if x_valid:                                                     #x좌표만 존재하면
        return abs(pos1[0] - pos2[0])                                   #두 점의 x좌표 거리 리턴
    if y_valid:                                                     #y좌표만 존재하면
        return abs(pos1[1] - pos2[1])                                   #두 점의 y좌표 거리 리턴
    print("\033[32mSortError: Cannot calculate distance\033[0m")           #x, y좌표가 모두 없으면 에러레벨로 로그 출력
    return None                                                     #빈 값 리턴        

def extract_rects(mask, min_area=0, min_w=0, min_h=0):                              #사각형 검출 함수
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)    #컨투어 검출
    contours = filter(lambda c: cv2.contourArea(c)>=min_area, contours)                 #최소 넓이 조건으로 컨투어 리스트 필터링

    rects = map(lambda c: cv2.boundingRect(c), contours)                                #컨투어에서 사각형 검출
    rects = filter(lambda r: r[2]>=min_w and r[3]>=min_h, rects)                        #최소 너비, 높이로 사각형 리스트 필터링
    return list(rects)                                                                  #필터링된 사각형 리스트 리턴


def sort_rect_size(rects):                                  #사각형 넓이순 정렬 함수
    return sorted(rects, key=lambda r: r[2]*r[3], reverse=True) #넓이 내림차순으로 정렬된 컨투어 리스트 리턴
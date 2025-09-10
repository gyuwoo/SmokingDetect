def is_smoking(detections, thres=100):
    persons = [d['center'] for d in detections if d['class'] == 'person']
    cigs = [d['center'] for d in detections if d['class'] == 'cigarette']
    smokes = [d['center'] for d in detections if d['class'] == 'smoke']

    for p in persons:
        for c in cigs:
            if dist(p, c) < thres:
                # smoke가 가까이 있으면 확신, 없어도 판단 가능
                if any(dist(p, s) < thres for s in smokes):
                    return "흡연 확실"  
                # smoke까지 감지된 경우
                else:
                    return "흡연 가능성 높음"  
                # smoke 없지만 person + cigarette 있음
    return "흡연 아님"

def dist(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) ** 0.5
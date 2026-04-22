import cv2
import numpy as np
import os

# -----------------------------
# GLOBAL VARIABLES
# -----------------------------
ri_history = []
ALPHA = 0.3
max_damage_frame = None
max_damage_score = 0

# -----------------------------
# ENHANCED ROAD MASK
# -----------------------------
def create_road_mask(frame):
    """Precise road detection excluding sky/buildings"""
    h, w = frame.shape[:2]
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_road = np.array([0, 0, 60])
    upper_road = np.array([180, 60, 190])
    road_color = cv2.inRange(hsv, lower_road, upper_road)
    
    # Strict road ROI
    roi_pts = np.array([[
        (int(w*0.1), int(h*0.65)),
        (int(w*0.9), int(h*0.65)), 
        (int(w*0.85), int(h*0.45)),
        (int(w*0.15), int(h*0.45))
    ]], dtype=np.int32)
    
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, roi_pts, 255)
    
    road_mask = cv2.bitwise_and(road_color, roi_mask)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel)
    
    return road_mask

# -----------------------------
# LANE DETECTION
# -----------------------------
def detect_lanes(gray, road_mask):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 120)
    edges = cv2.bitwise_and(edges, edges, mask=road_mask)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40, 
                           minLineLength=30, maxLineGap=25)
    
    lane_mask = np.zeros_like(gray)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            slope = abs((y2-y1)/(x2-x1+1e-6))
            if slope < 0.4:
                cv2.line(lane_mask, (x1,y1), (x2,y2), 255, 4)
    
    return lane_mask

# -----------------------------
# ROAD STUDS DETECTION
# -----------------------------
def detect_studs(gray, road_mask):
    masked_gray = cv2.bitwise_and(gray, gray, mask=road_mask)
    _, bright = cv2.threshold(masked_gray, 200, 255, cv2.THRESH_BINARY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    stud_mask = np.zeros_like(gray)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 50 < area < 800:
            cv2.drawContours(stud_mask, [cnt], -1, 255, -1)
    
    return stud_mask

# -----------------------------
# SIGN BOARD DETECTION
# -----------------------------
def detect_signboards(frame, road_mask):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 180)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    sign_mask = np.zeros_like(gray)
    h, w = frame.shape[:2]
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 1000 < area < 15000:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            
            if len(approx) == 4:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cy = int(M["m01"] / M["m00"])
                    if cy < h * 0.5:
                        cv2.drawContours(sign_mask, [cnt], -1, 255, -1)
    
    return sign_mask

# -----------------------------
# ALL ROAD FEATURES
# -----------------------------
def get_all_road_features(frame, gray):
    road_mask = create_road_mask(frame)
    
    lanes = detect_lanes(gray, road_mask)
    studs = detect_studs(gray, road_mask)
    signs = detect_signboards(frame, road_mask)
    
    all_features = cv2.bitwise_or(lanes, studs)
    all_features = cv2.bitwise_or(all_features, signs)
    
    if np.sum(all_features) < 100:
        all_features = road_mask * 0.3  # Faded road
    
    return road_mask, all_features.astype(np.uint8), lanes, studs, signs

# -----------------------------
# DAMAGE DETECTION
# -----------------------------
def detect_damaged_areas(gray, road_mask):
    masked = cv2.bitwise_and(gray, gray, mask=road_mask)
    
    lap = cv2.Laplacian(masked, cv2.CV_64F).var()
    edges = cv2.Canny(masked, 60, 140)
    edge_density = np.sum(edges) / (edges.size * 255)
    
    _, dark = cv2.threshold(masked, 85, 255, cv2.THRESH_BINARY_INV)
    dark_density = np.sum(dark) / (dark.size * 255)
    
    damage_score = lap * 0.3 + edge_density * 2000 * 0.4 + dark_density * 2000 * 0.3
    
    damage_vis = np.zeros_like(gray)
    if damage_score > 8:
        kernel = np.ones((4,4), np.uint8)
        cracks = cv2.dilate(edges, kernel, iterations=2)
        potholes = cv2.dilate(dark, kernel, iterations=1)
        damage_vis = cv2.bitwise_or(cracks, potholes)
    
    return damage_vis, round(damage_score, 2)

# -----------------------------
# REFLECTION INDEX
# -----------------------------
def calculate_reflection_index(gray, feature_mask):
    masked = cv2.bitwise_and(gray, gray, mask=feature_mask)
    _, bright = cv2.threshold(masked, 145, 255, cv2.THRESH_BINARY)
    bright_pixels = masked[bright == 255]
    
    if len(bright_pixels) < 30:
        return 15.0
    
    mean_val = np.mean(bright_pixels)
    std_val = np.std(bright_pixels)
    
    ri = (mean_val / 255 * 0.65 + std_val / 255 * 0.35) * 100
    return round(min(ri, 100), 1)

# -----------------------------
# SMOOTHING & ANALYSIS
# -----------------------------
def smooth_ri(value):
    global ri_history
    ri_history.append(value)
    if len(ri_history) > 12:
        ri_history.pop(0)
    
    if len(ri_history) == 1:
        return value
    
    smoothed = ri_history[0]
    for v in ri_history[1:]:
        smoothed = ALPHA * v + (1-ALPHA) * smoothed
    return round(smoothed, 1)

def assess_damage(ri):
    if ri >= 60: return 10, "EXCELLENT"
    elif ri >= 45: return 30, "GOOD" 
    elif ri >= 30: return 55, "FAIR"
    elif ri >= 15: return 80, "POOR"
    else: return 95, "CRITICAL"

def get_confidence(road_mask, features, damage):
    road_pct = np.sum(road_mask==255) / road_mask.size * 100
    feat_pct = np.sum(features==255) / features.size * 100
    dmg_pct = np.sum(damage==255) / damage.size * 100 * 0.5
    return int(min(95, road_pct * 0.5 + feat_pct * 0.3 + dmg_pct))

# -----------------------------
# FIXED OVERLAY (CV2 ERROR SOLVED)
# -----------------------------
def apply_colored_overlay(base_img, mask, color, alpha=0.4):
    """Safe overlay function - fixes CV2 type error"""
    overlay = base_img.copy()
    overlay[mask == 255] = color
    
    output = base_img.copy()
    cv2.addWeighted(base_img, 1.0 - alpha, overlay, alpha, 0, output)
    return output

# -----------------------------
# MAIN PROCESSOR (FIXED)
# -----------------------------
def process_frame(frame):
    global max_damage_frame, max_damage_score
    
    frame = cv2.resize(frame, (1024, 576))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    road_mask, features, lanes, studs, signs = get_all_road_features(frame, gray)
    damage_mask, damage_score = detect_damaged_areas(gray, road_mask)
    
    ri_raw = calculate_reflection_index(gray, features)
    ri = smooth_ri(ri_raw)
    damage_pct, condition = assess_damage(ri)
    conf = get_confidence(road_mask, features, damage_mask)
    
    # Track max damage
    if np.sum(damage_mask) > max_damage_score:
        max_damage_score = np.sum(damage_mask)
        max_damage_frame = frame.copy()
        if max_damage_score > 1000:
            print(f"📸 MAX DAMAGE: {damage_score:.1f}")
    
    # -----------------------------
    # PERFECT 3-TIER OVERLAY (FIXED)
    # -----------------------------
    result = frame.copy()
    
    # 1. ROAD - Light Red (RGB: 50,10,10)
    result = apply_colored_overlay(result, road_mask, [50, 10, 10], alpha=0.3)
    
    # 2. FEATURES - Medium Red (RGB: 100,20,20) 
    result = apply_colored_overlay(result, features, [100, 20, 20], alpha=0.6)
    
    # 3. DAMAGE - Bright Red (RGB: 0,0,255)
    result = apply_colored_overlay(result, damage_mask, [0, 0, 255], alpha=0.85)
    
    # -----------------------------
    # INFO DISPLAY
    # -----------------------------
    white = (255, 255, 255)
    yellow = (0, 255, 255)
    green = (0, 255, 0)
    
    cv2.putText(result, f"RI: {ri}/100", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, white, 2)
    cv2.putText(result, f"Condition: {condition}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, yellow, 2)
    cv2.putText(result, f"Damage: {damage_pct}%", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.75, green, 2)
    cv2.putText(result, f"Confidence: {conf}%", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.75, white, 2)
    cv2.putText(result, f"Score: {damage_score:.1f}", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.65, yellow, 2)
    
    lane_cnt = np.sum(lanes==255) // 50
    stud_cnt = np.sum(studs==255) // 100
    cv2.putText(result, f"Lanes:{lane_cnt} Studs:{stud_cnt}", (20, 225), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, white, 1)
    
    cv2.putText(result, "ESC:Exit | Auto-save worst damage", (20, 555), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, green, 1)
    
    return result

# -----------------------------
# MAIN (ROBUST)
# -----------------------------
def main():
    global max_damage_frame, max_damage_score
    
    path = input("Enter image/video path or 'webcam': ").strip()
    
    if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        img = cv2.imread(path)
        if img is None:
            print("❌ Cannot load image!")
            return
        result = process_frame(img)
        cv2.imshow("🚗 ROAD ANALYZER", result)
        cv2.waitKey(0)
        return
    
    cap = cv2.VideoCapture(0 if path.lower()=='webcam' else path)
    if not cap.isOpened():
        print("❌ Cannot open video!")
        return
    
    print("🎥 Analyzing... (ESC to exit)")
    frame_cnt = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_cnt += 1
        if frame_cnt % 2 == 0:
            result = process_frame(frame)
            cv2.imshow("🚗 ROAD ANALYZER", result)
        
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if max_damage_frame is not None and max_damage_score > 500:
        filename = f"WORST_DAMAGE_score_{int(max_damage_score)}.jpg"
        cv2.imwrite(filename, max_damage_frame)
        print(f"💾 SAVED: {filename}")

if __name__ == "__main__":
    main()
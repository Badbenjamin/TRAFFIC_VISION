
import numpy as np
import cv2
import time as time
from ultralytics import YOLO
import math
from sklearn.cluster import KMeans
from sklearn.utils import shuffle
from collections import deque
from collections import Counter
from time import perf_counter
import pyo 

model = YOLO("yolov8n-seg.pt") 

# Henry Hudson Pkwy at W. 138 Street
# url_1 = 'https://s9.nysdot.skyvdn.com/rtplive/R11_231/playlist.m3u8'
# Henry Hudson Pkwy at La Salle Street
url_2 = 'https://s7.nysdot.skyvdn.com/rtplive/R11_258/playlist.m3u8'

url_3 = 'https://s7.nysdot.skyvdn.com/rtplive/R11_259/playlist.m3u8'
# Open a sample video available in sample-videos
# Henry Hudson Pkwy at W. 150 St
url_4 = 'https://s9.nysdot.skyvdn.com/rtplive/R11_235/playlist.m3u8'

# Henry Hudson Pkwy at W. 66 Street
url_5 = 'https://s9.nysdot.skyvdn.com/rtplive/R11_242/playlist.m3u8'
# Henry Hudson Pkwy at W. 177 Street
# url_6 = 'https://s7.nysdot.skyvdn.com/rtplive/R11_267/playlist.m3u8'

# harlem river drive
# url_7 = 'https://s7.nysdot.skyvdn.com/rtplive/R11_153/playlist.m3u8'
# ts
# ts_url = 'https://nyctmc.org/api/cameras/1927b469-e2dc-4943-a70c-e6e52fd4c48c/image'
# west st
# url_8 = 'https://s9.nysdot.skyvdn.com/rtplive/R11_275/playlist.m3u8'

# tz bridge I87 NB NYSTA Gov. Cuomo Bridge MM 13.3
url_9 = 'https://s9.nysdot.skyvdn.com/rtplive/R8_083/playlist.m3u8'

# at north of croton 
# url_10 = 'https://s9.nysdot.skyvdn.com/rtplive/R8_098/playlist.m3u8'
url_arr = [url_2, url_3, url_4, url_5]
url_index = 0
vcap = cv2.VideoCapture(url_5, cv2.CAP_FFMPEG)

source_frame_rate = vcap.get(cv2.CAP_PROP_FPS)
width = int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Width: {width}")
print(f"Height: {height}")

# information for all detected objects
# entries are deleted when they are not present in the latest result, AND have been in dict for over 30 frames. 
detected_vehicles_dict = {}

# TOTAL FRAME COUNT AND CACHE OF 30 PREV FRAME IMAGES
current_frame_number = 0
trail_lenght_frames = 15
# prev_frames_array[-1] newest frame
# prev_frames_array[0] oldest frame 
prev_frames_array = deque(maxlen=trail_lenght_frames)

TARGET_FPS = source_frame_rate
frame_time = 1.0 / TARGET_FPS
# print('sfr',source_frame_rate)
if not vcap.isOpened():
   print("File Cannot be Opened")



# image processing functions
# split into process frame, 
# - takes frame and result, returns an object of objects for each detected object
# - later, make a function that composites the objects onto the final frame. 
def processFrame(frame, H, W, result):
    img = frame
    # img_copy = img.copy()

    # INIT MASKS
    obj1_bg0_mask = np.zeros((H,W), np.uint8)
    object_color_layer_mask = np.zeros_like(img)

    # reslt loop 
    if result.masks is not None and result.masks.xy and result.boxes.id is not None:
        object_ids = result.boxes.id.int().cpu().tolist()
        masks_xy = result.masks.xy
        for obj_id, poly in zip(object_ids, masks_xy):
            # print(poly)
            # YOLO result produces float coordinates, cv2 takes int
            polygon_points = poly.astype(np.int32)
            # cls_id = int(result.boxes.cls[i])
            

            cv2.fillPoly(object_color_layer_mask, [polygon_points], (int(50), int(205), int(50))) 

            
            # BOOLEAN MASK ASSIGNMENT
            # inside detected obj POLYS, set pixels to 1
            cv2.fillPoly(obj1_bg0_mask, [polygon_points], 1)

            # label objects with ids
            M = cv2.moments(polygon_points)
            if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        # Draw object ID
                        cv2.putText(
                            frame,
                            f"ID: {obj_id}",
                            (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA
                        )
    # OUTSIDE OF MASKING LOOP
    # convert bg fg mask to boolean arrays
    background0_foreground1_mask_boolean_array = np.where(obj1_bg0_mask == 1, True, False)
    

    # COMBINE LAYERS 
    just_objects =  np.full_like(img, (0, 0, 0))
    just_objects[background0_foreground1_mask_boolean_array] = img.copy()[background0_foreground1_mask_boolean_array]
    tinted_objects = cv2.addWeighted(just_objects, 0.5, object_color_layer_mask, 0.5, 0)
    img[background0_foreground1_mask_boolean_array] = tinted_objects[background0_foreground1_mask_boolean_array]

    return img



# return sorted list of obj ids by distance from camera?
# add key that is dist from cam to each obj? 
def create_obj_ids_sorted_arr_close_to_far(width, height, detected_vehicles_dict):

    object_id_distance_tuple_array = []
    # assume camera is middle bottom of frame
    x1 = int(width/2)
    y1 = int(0)
    current_detected_object_ids = detected_vehicles_dict.keys()
    
    # d = sqrt( (x2 - x1)² + (y2 - y1)² )

    for current_detected_object_id in current_detected_object_ids:
        detected_obj_xy_coordinates = detected_vehicles_dict[current_detected_object_id]['xy_coords'][-1]
        x2 = detected_obj_xy_coordinates[0]
        y2 = detected_obj_xy_coordinates[1]

        dist_from_cam = math.sqrt(((x2-x1)**2) + ((y2-y1)**2))
        # print('object', current_detected_object_id, 'is', dist_from_cam, 'px away from camera')
        id_dist_tuple = (current_detected_object_id, dist_from_cam)
        object_id_distance_tuple_array.append(id_dist_tuple)
    # print(object_id_distance_tuple_array)

    object_id_dist_tuple_array_close_to_far = sorted(object_id_distance_tuple_array, key=lambda tuple: tuple[1], reverse=True)
    object_ids_sorted_by_distance_close_to_far = [object_id_dist[0] for object_id_dist in object_id_dist_tuple_array_close_to_far]
    return object_ids_sorted_by_distance_close_to_far

def mapV(value, inMin, inMax, outMin, outMax):
    return outMin + (outMax - outMin)*((value - inMin)/(inMax - inMin))

# return TOWARDS or AWAY
def return_direction(current_object, frame_range, current_frame):
    # should closer objects have a higher px movement threshold than further away objects? 
    
    current_object_id = current_object['id']
    current_object_xy_array = current_object['xy_coords']
    current_object_last_frame = current_object['last_recorded_frame']
    close_threshold = 4
    far_threshold = 2
    # print(current_object_last_frame)
    if len(current_object_xy_array) >= frame_range:
        current_frame_y = current_object_xy_array[-1][1]
        # 
        prev_coord_index = len(current_object_xy_array) - frame_range
        prev_frame_y = current_object_xy_array[prev_coord_index][1]
        # print(last_frame_xy, prev_frame_xy)
        # print(current_object_id, last_frame_y, three_frames_ago_y)
        threshold_px = mapV(current_frame_y, 0, height, close_threshold, far_threshold)
        # print(current_object_id, threshold_px, current_frame_y, prev_frame_y)
        y_delta = current_frame_y - prev_frame_y
        # pos is away neg is towards 


        if y_delta < 0 and abs(y_delta) > threshold_px:
            return "AWAY"
        elif y_delta > 0 and abs(y_delta) > threshold_px: 
            return "TOWARDS"
        elif abs(y_delta) <= threshold_px:
            return "NO_MOVEMENT"
        # does this make sense?
        elif (current_frame - current_object_last_frame) > 3:
            # should be able to tell the difference between a lost object and a stopped object
            return "LOST"
        else:
            return"OTHER"
    else: 
        return "Not Enough Info"

# label
FONT = cv2.FONT_HERSHEY_SIMPLEX
DIRECTION_COLORS = {              # BGR
    "TOWARDS": (0, 0, 255),       # red
    "AWAY": (0, 200, 0),          # green
    "NO_MOVEMENT": (200, 200, 200),
}

# clauds lable drawer 
def draw_labels(img, H, W, font_scale=0.5, thickness=1):
    for object_id, obj in detected_vehicles_dict.items():
        if not obj['xy_coords']:
            continue

        x, y = obj['xy_coords'][-1][:2]
        direction = obj.get('direction_mode', 'NO_DIRECTION')
        text = f"ID {object_id} {direction}"

        (tw, th), base = cv2.getTextSize(text, FONT, font_scale, thickness)
        tx = int(min(max(x, 0), W - tw - 4))
        ty = int(min(max(y, th + 2), H - base - 2))

        cv2.rectangle(img, (tx - 2, ty - th - 2), (tx + tw + 2, ty + base), (0, 0, 0), -1)
        cv2.putText(img, text, (tx, ty), FONT, font_scale,
                    DIRECTION_COLORS.get(direction, (255, 255, 255)), thickness, cv2.LINE_AA)
    return img

# dt1
def draw_trails1(frame, H, W, object_ids_sorted_close_to_far_array):
    
    img = frame.copy()
    if not object_ids_sorted_close_to_far_array or not detected_vehicles_dict or not prev_frames_array:
        return img
    
    if object_ids_sorted_close_to_far_array is not None and len(detected_vehicles_dict.keys()) > 0 and len(prev_frames_array) > 0:
        
        # loop through array of sorted object ids, starting with FURTHEST
        # draw furhtest objects first so closer ones can be layerd on top
        prev_frames_oldest_to_newest = list(prev_frames_array)
        prev_frames_newest_to_oldest = list(prev_frames_array)[::-1]
        array_sorted_far_to_close = object_ids_sorted_close_to_far_array[::-1]
        for i, detected_object_id in enumerate(array_sorted_far_to_close):
            current_object = detected_vehicles_dict[detected_object_id]
            direction_mode= current_object['direction_mode']
            # print(detected_object_id, direction_mode)
            current_object_polygons_array_n_to_o = list(current_object['polys'])[::-1]
            current_object_polygons_array_o_to_n = list(current_object['polys'])
            
            # print(detected_object_id, direction)
            polygons = None
            previous_frames = None
            continue_render = True
            # Why is away popping on? 
            if direction_mode == "AWAY":  
                polygons = current_object_polygons_array_n_to_o
                previous_frames = prev_frames_newest_to_oldest
            elif direction_mode == "TOWARDS":
                polygons = current_object_polygons_array_o_to_n
                previous_frames = prev_frames_oldest_to_newest
            else:
                continue_render = False

            x = current_object['xy_coords'][-1][0]
            y = current_object['xy_coords'][-1][1]
            # if previous_frames and (len(previous_frames) is not len(polygons)):
            #     print(len(previous_frames), len(polygons))
            # number_of_saved_polys = len(polygons)
            # will need to reverse something depending on VEHICLE DIRECTION ****
            if continue_render and (len(prev_frames_newest_to_oldest) >= len(polygons)):
                for j, polygon_points in enumerate(polygons):
                    # buffer so that old objects can still draw from the 30 frame cache?
                    # what if frames (poly save) are skipped but object is still tracked?
                    if j <= len(previous_frames):
                        # grab frame that correstponds to when poly was recorded
                        # go only as far back as polygon points
                        # currently this starts at the first frame
                        if direction_mode == "AWAY":
                            frame_from_the_past = previous_frames[j]
                        elif direction_mode == "TOWARDS":
                            start_index = (len(previous_frames) - len(polygons)) + j
                            # print('si', start_index)
                            frame_from_the_past = previous_frames[start_index]

                        # CLAUDE
                        poly32 = np.asarray(polygon_points, np.int32)
                        # return smallest rect containing the object in x,y, width, height format (top left corner plus w & h)
                        x, y, w, h = cv2.boundingRect(poly32)
                        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        # init masks
                        # obj1_bg0_mask = np.zeros((H,W), np.uint8) # old code
                        # obj1_bg0_mask = np.zeros((y1 - y0, x1 - x0), np.uint8) # OLD CODE
                        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                        
                        # assign 1s to object, 0s to bg
                        # cv2.fillPoly(obj1_bg0_mask, [polygon_points], 1) # OLD CODE
                        cv2.fillPoly(mask, [poly32 - (x0, y0)], 255) #
                                           

                        # opacity: 1.0 at j = 0 (newest), falling to 0.0 at j = 10 (oldest)
                        if direction_mode == "AWAY":
                            visibility = max(0.0, 1.0 - j / trail_lenght_frames)
                        elif direction_mode == "TOWARDS":
                            visibility = max(0.0, j / trail_lenght_frames)


                        # CLAUDE
                        object = img[y0:y1, x0:x1]                             # view, not a copy
                        old = frame_from_the_past[y0:y1, x0:x1]
                        blended = cv2.addWeighted(old, visibility, object, 1.0 - visibility, 0)
                        
                        cv2.copyTo(blended, mask, object)
                        
    # THINK ABOUT RELATIONSHIP BETWEEN NUMBER OF POLYS AND HOW LONG THE CUTOUT IMG PERSISTS
        return img
    else:
        return img
    
# might need to add bounding boxes to improve performance so as not to copy whole images for composite
def draw_trails2(frame, H, W, object_ids_sorted_close_to_far_array):
    
    img = frame.copy()
    if not object_ids_sorted_close_to_far_array or not detected_vehicles_dict or not prev_frames_array:
        return img
    
    if object_ids_sorted_close_to_far_array is not None and len(detected_vehicles_dict.keys()) > 0 and len(prev_frames_array) > 0:
        
        # loop through array of sorted object ids, starting with FURTHEST
        # draw furhtest objects first so closer ones can be layerd on top
        # prev_frames_oldest_to_newest = list(prev_frames_array)
        prev_frames_newest_to_oldest = list(prev_frames_array)[::-1]
        ids_sorted_far_to_close = object_ids_sorted_close_to_far_array[::-1]
        for i, detected_object_id in enumerate(ids_sorted_far_to_close):
            current_object = detected_vehicles_dict[detected_object_id]
            if current_object is None:
                continue
            direction_mode= current_object['direction_mode']

            if direction_mode not in ("AWAY", "TOWARDS"):
                current_object['visible_trail'] = 0                           # restart the reveal
                continue
            # print(detected_object_id, direction_mode)
            current_object_polygons_array_n_to_o = list(current_object['polys'])[::-1]
            # current_object_polygons_array_o_to_n = list(current_object['polys'])

            # reveal one more segment per frame, capped by what exists
            current_object['visible_trail'] = min(current_object.get('visible_trail', 0) + 1, len(current_object_polygons_array_n_to_o), trail_lenght_frames)

            # is this a number? 
            trail = current_object['visible_trail']
            print('trail', trail)
            # print(detected_object_id, direction)

            # age 0 = newest; poly k pairs with frame k from the newest end
            # how does this work? age is i and poly, past 
            pairs = [(age, poly, past_frame)
                    for age, (poly, past_frame) in enumerate(zip(current_object_polygons_array_n_to_o[:trail], prev_frames_newest_to_oldest))]
            print('what are pairs?', pairs)

            if direction_mode == "TOWARDS":
                pairs.reverse()                                  # oldest drawn first, newest on top
            # polygons = None
            # previous_frames = None
            # continue_render = True
            # Why is away popping on? 
            # if direction_mode == "AWAY":  
            #     polygons = current_object_polygons_array_n_to_o
            #     previous_frames = prev_frames_newest_to_oldest
            # elif direction_mode == "TOWARDS":
            #     polygons = current_object_polygons_array_o_to_n
            #     previous_frames = prev_frames_oldest_to_newest
            # else:
            #     continue_render = False

            # x = current_object['xy_coords'][-1][0]
            # y = current_object['xy_coords'][-1][1]
            # if previous_frames and (len(previous_frames) is not len(polygons)):
            #     print(len(previous_frames), len(polygons))
            # number_of_saved_polys = len(polygons)
            # will need to reverse something depending on VEHICLE DIRECTION ****
            # if continue_render and (len(prev_frames_newest_to_oldest) >= len(polygons)):
            for age, polygon_points, past_frame in pairs:
                # buffer so that old objects can still draw from the 30 frame cache?
                # what if frames (poly save) are skipped but object is still tracked?
                # if j <= len(previous_frames):
                    # grab frame that correstponds to when poly was recorded
                    # go only as far back as polygon points
                    # currently this starts at the first frame
                    # if direction_mode == "AWAY":
                    #     frame_from_the_past = previous_frames[j]
                    # elif direction_mode == "TOWARDS":
                    #     start_index = (len(previous_frames) - len(polygons)) + j
                    #     # print('si', start_index)
                    #     frame_from_the_past = previous_frames[start_index]

                    # CLAUDE
                poly32 = np.asarray(polygon_points, np.int32)
                # return smallest rect containing the object in x,y, width, height format (top left corner plus w & h)
                x, y, w, h = cv2.boundingRect(poly32)
                x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                if x1 <= x0 or y1 <= y0:
                    continue
                # init masks
                # obj1_bg0_mask = np.zeros((H,W), np.uint8) # old code
                # obj1_bg0_mask = np.zeros((y1 - y0, x1 - x0), np.uint8) # OLD CODE
                mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
                
                # assign 1s to object, 0s to bg
                # cv2.fillPoly(obj1_bg0_mask, [polygon_points], 1) # OLD CODE
                cv2.fillPoly(mask, [poly32 - (x0, y0)], 255) #
                                    

                # IS THIS RIGHT?
                # opacity: 1.0 at j = 0 (newest), falling to 0.0 at j = 10 (oldest)
                if direction_mode == "AWAY":
                    visibility = max(0.0, 1.0 - age / trail_lenght_frames)
                elif direction_mode == "TOWARDS":
                    visibility = max(0.0, age / trail_lenght_frames)


                # CLAUDE
                object = img[y0:y1, x0:x1]                             # view, not a copy
                old = past_frame[y0:y1, x0:x1]
                blended = cv2.addWeighted(old, visibility, object, 1.0 - visibility, 0)
                
                cv2.copyTo(blended, mask, object)
                        
    # THINK ABOUT RELATIONSHIP BETWEEN NUMBER OF POLYS AND HOW LONG THE CUTOUT IMG PERSISTS
        return img
    

def create_detected_vehicle_dict(result, current_frame_number):

    if result.masks is not None and result.boxes.id is not None:
            new_vehicle_dict = {
                     'id' : None,
                     'first_recorded_frame' : None,
                     'last_recorded_frame' : None,
                     'direction' : [],
                     'direction_mode' : None,
                     'polys' : deque(maxlen=trail_lenght_frames),
                     "xy_coords" : [],
                     "osc_trig" : False
                }
            
            object_ids = result.boxes.id.int().cpu().tolist()
            masks_xy = result.masks.xy
            for obj_id, poly in zip(object_ids, masks_xy):

                polygon_points = poly.astype(np.int32)

                M = cv2.moments(polygon_points)
                if M["m00"] != 0:
                    x = int(M["m10"] / M["m00"])
                    y = int(M["m01"] / M["m00"])

                xy_tuple = (x,y)

                new_vehicle_dict['id'] = obj_id
                new_vehicle_dict['last_recorded_frame'] = current_frame_number
                # new_vehicle_dict['polys'].append(polygon_points)
                new_vehicle_dict['xy_coords'].append(xy_tuple)


                if obj_id not in detected_vehicles_dict:
                     detected_vehicles_dict[obj_id] = new_vehicle_dict
                     detected_vehicles_dict[obj_id]['first_recorded_frame'] = current_frame_number
                else:
                    #  moved. only add polys once direction is dertermined
                    #  detected_vehicles_dict[obj_id]['polys'].append(polygon_points)
                     detected_vehicles_dict[obj_id]['xy_coords'].append(xy_tuple)
                     detected_vehicles_dict[obj_id]['last_recorded_frame'] = current_frame_number
                    #  how do i write direction? 
                     lookup_window = 3
                     detection_list_len_min = 3
                     if len(detected_vehicles_dict[obj_id]['xy_coords']) >= lookup_window:
                         detected_vehicles_dict[obj_id]['direction'].append(return_direction(detected_vehicles_dict[obj_id], lookup_window, current_frame_number))
                     if len(detected_vehicles_dict[obj_id]['direction']) > detection_list_len_min:
                         detected_vehicles_dict[obj_id]['direction_mode'] = Counter(detected_vehicles_dict[obj_id]['direction']).most_common(1)[0][0]
                    # maybe a better idea to pop on and pop off polys once object is detected and later lost
                     if detected_vehicles_dict[obj_id]['direction_mode']:
                         detected_vehicles_dict[obj_id]['polys'].append(polygon_points)

    # print('first&last', obj_id, detected_vehicles_dict[obj_id]['first_recorded_frame'], detected_vehicles_dict[obj_id]['last_recorded_frame'])

def clear_expired_detected_objects(result, detected_vehicles_dict, current_frame_number):
    print(detected_vehicles_dict.keys())
    # IF OBJECT NOT DETECTED POP OLDEST POLYS FOR EACH FRAME PAST LAST RECORDED FRAME?
    # pay attention to this. Am I letting old objects linger too long in the draw loop
    # what if they are cleared after the length of their poly array? 
    # max_frames = trail_lenght_frames + (trail_lenght_frames /2)
    if result.boxes.id is not None and len(detected_vehicles_dict) > 0:
        current_detected_object_ids = result.boxes.id.int().cpu().tolist()
        saved_detected_object_ids = list(detected_vehicles_dict.keys())

        for saved_object_id in saved_detected_object_ids :
            # current_frame_number = detected_vehicles_dict[saved_object_id]['last_recorded_frame']
            # print(current_frame_number)
            frame_delta = int(current_frame_number) - int(detected_vehicles_dict[saved_object_id]['last_recorded_frame'])
            # print('frame delt', saved_object_id, frame_delta)
            # delete object if it is not in current results AND last frame has not been updated for 30 frames or more
            if frame_delta >= trail_lenght_frames and (len(detected_vehicles_dict[saved_object_id]['polys']) > 0):
                # print('deleted', saved_object_id, frame_delta)
                # del detected_vehicles_dict[saved_object_id]
                # if (len(detected_vehicles_dict[saved_object_id]['polys']) >= frame_delta):
                    # n = min(frame_delta, len(detected_vehicles_dict[saved_object_id]['polys']), len(prev_frames_array))  
                    # for item in range(n):
                        # print(len(detected_vehicles_dict[saved_object_id]['polys']))
                detected_vehicles_dict[saved_object_id]['polys'].popleft()
                # continue
                    # del detected_vehicles_dict[saved_object_id]
            else:
                # print('delete', saved_object_id)
                del detected_vehicles_dict[saved_object_id]
    else:
         print('no results')
         return

GRACE_FRAMES = 10
POP_INTERVAL = 1
# split into clear objects and pop remaining frames, which will occur before object is cleared.
def clear_expired_detected_objects2(result, detected_vehicles_dict, current_frame_number):
    if not detected_vehicles_dict:
        return

    # IDs seen in this frame (empty set if nothing detected)
    if result.boxes.id is not None:
        current_ids = set(result.boxes.id.int().cpu().tolist())
    else:
        current_ids = set()

    for object_id in list(detected_vehicles_dict.keys()):
        if object_id in current_ids:
            continue  # still being tracked, nothing to expire

        obj = detected_vehicles_dict[object_id]
        last_seen = int(obj['last_recorded_frame'])
        frame_delta = current_frame_number - int(obj['last_recorded_frame'])

        # Only start retracting the trail once the object has been missing
        # for a short grace period (helps with brief tracker dropouts)
        if frame_delta < GRACE_FRAMES:
            continue

        # if len(obj['polys']) > 0:
        #     obj['polys'].popleft()  # retract trail one segment per frame

        # First pop is measured from when the grace period ended
        last_pop = obj.get('last_pop_frame', last_seen + GRACE_FRAMES - POP_INTERVAL)

        if current_frame_number - last_pop >= POP_INTERVAL:
            if len(obj['polys']) > 0:
                obj['polys'].popleft()
            obj['last_pop_frame'] = current_frame_number

        if len(obj['polys']) == 0:
            del detected_vehicles_dict[object_id]              

# SHOULD I SPLIT THIS UP SO IT DOESN'T FIT ON EVERY FRAME?
def quantize(frame):
    n_colors = 32
    img = frame.copy() 
    img_RBG = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # normalize pixels from 0-1
    img_RBG_np = np.array(img_RBG, dtype=np.float64) / 255

    # Load Image and transform to a 2D numpy array.
    h, w, c = original_shape = tuple(img_RBG_np.shape)
    assert c == 3
    image_array = np.reshape(img_RBG_np, (h * w, c))

    image_array_sample = shuffle(image_array, random_state=0, n_samples=1_000)
    kmeans = KMeans(n_clusters=n_colors, random_state=0).fit(image_array_sample)

    # t0 = time()
    labels = kmeans.predict(image_array)

    def recreate_image(codebook, labels, h, w):
        """Recreate the (compressed) image from the code book & labels"""
        return codebook[labels].reshape(h, w, -1)
    # recreate img, turn 0-1 pixels back into 0-255, set as 8-bit, then convert back to BGR
    return cv2.cvtColor((recreate_image(kmeans.cluster_centers_, labels, h, w)*255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def quantize2(frame):
    n_colors = 8
    img = frame.copy() 
    img_RBG = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # normalize pixels from 0-1
    img_RBG_np = np.array(img_RBG, dtype=np.float64) / 255

    # Load Image and transform to a 2D numpy array.
    h, w, c = tuple(img_RBG_np.shape)
    assert c == 3
    image_array = np.reshape(img_RBG_np, (h * w, c))

    image_array_sample = shuffle(image_array, random_state=0, n_samples=1_000)
    kmeans = KMeans(n_clusters=n_colors, random_state=0).fit(image_array_sample)

    # print('cluster centers', kmeans.cluster_centers_)

    # t0 = time()
    labels = kmeans.predict(image_array)
    # print('labels', labels)
    

    counts = np.bincount(labels, minlength=n_colors)
    # print(counts)
    proportions = sorted([float(round(((count / (h*w)) * 100), 2)) for count in counts], reverse=True)
    return proportions
    # def recreate_image(codebook, labels, h, w):
    #     """Recreate the (compressed) image from the code book & labels"""
    #     return codebook[labels].reshape(h, w, -1)
    # # recreate img, turn 0-1 pixels back into 0-255, set as 8-bit, then convert back to BGR
    # return cv2.cvtColor((recreate_image(kmeans.cluster_centers_, labels, h, w)*255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def quantize3(frame, n_colors=8, size=(64, 36)):
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)   # ~2,300 pixels
    pixels = small.reshape(-1, 3).astype(np.float32) / 255          # BGR is fine, we only need clusters

    kmeans = KMeans(n_clusters=n_colors, n_init=1, random_state=0).fit(pixels)
    counts = np.bincount(kmeans.labels_, minlength=n_colors)

    proportions = np.sort(counts / counts.sum() * 100)[::-1]
    return np.round(proportions, 2).tolist()

# SOUND

# Creates a Server object with default arguments.
s = pyo.Server(duplex=0, buffersize=1024) 

# pyo.pa_list_devices()
# s.setOutputDevice(1)
# Boots the server. This step initializes audio and midi streams.
# Audio and midi configurations (if any) must be done before that call.
s.boot()
# print(s)

# Starts the server. This step activates the server processing loop.
s.start()

# can i acomplish this without creating a new array, just using detected_vehicles_dict?
# eventually, this array should contain info that modulates the sound of the osc
# def create_current_vehicle_array(detected_vehicles_dict, current_frame_number):
#     # detected_vehicles_list = list(detected_vehicles_dict.values())
#     currently_tracked_vehicles = []
#     for vehicle_id in detected_vehicles_dict:
#         current_vehicle = detected_vehicles_dict[vehicle_id]
#         current_vehicle_last_recorded_frame = current_vehicle['last_recorded_frame']
#         if (vehicle_id not in currently_tracked_vehicles) and (current_vehicle_last_recorded_frame == current_frame_number):
#             currently_tracked_vehicles.append((vehicle_id, 'not_playing'))
#         elif (vehicle_id in currently_tracked_vehicles) and (current_vehicle_last_recorded_frame == current_frame_number):
#             currently_tracked_vehicles.remove(vehicle_id)
#     return currently_tracked_vehicles

C_MAJOR_HZ = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]
#              C4      D4      E4      F4      G4      A4      B4      C5
C3_PENTATONIC_HZ = [130.81, 146.83, 164.81, 196.00, 220.00, 261.63]
C2_PENTATONIC_HZ = [65.41, 73.42, 82.41, 98.00, 110.00, 130.81]
C2_BASS_HZ = [65.41, 98.00, 130.81]
#                    C2     D2     E2     G2     A2      C3
# C_PENTATONIC_HZ_LEAD = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
#   C4      D4      E4      G4     A4     C5
C_PENTATONIC_HZ_LEAD = [261.63, 329.63, 293.66, 440.0, 392.0, 587.33, 523.25,783.99, 659.25, 1046.50, 880.00]
lead_note_index = 0
bass_note_index = 0
step = 1
# current_note = len(c)

# Split up lead and bass oscs so they can be filtered separately?
# filter speed and depth affected by len(detected vehicles)?
active_oscillators = {}
max_lead_mul = 0.16
def start_lead_osc(object_id, current_note_hz):
    if object_id not in active_oscillators:

        freq = current_note_hz 
        # print(object_id, freq)
        adsr  = pyo.Adsr(attack=0.1, decay=0.1, sustain=0.7, release=1.5, dur=0.0, mul=max_lead_mul)
        osc = pyo.Sine(freq=freq, mul=adsr)
        pan = pyo.Pan(osc, outs=2, pan=0.5, spread=0.5).out()
        adsr.play()
        active_oscillators[object_id] =(osc, adsr, freq, pan)
max_bass_mul = .06
def start_bass_osc(object_id, current_note_hz):
    if object_id not in active_oscillators:

        freq = current_note_hz 
        # print(object_id, freq)
        adsr  = pyo.Adsr(attack=0.1, decay=0.1, sustain=0.7, release=1.5, dur=0.0, mul=max_bass_mul)
        osc = pyo.SineLoop(freq=current_note_hz, feedback=0.3, mul=adsr)
        pan = pyo.Pan(osc, outs=2, pan=0.5, spread=0.5).out()
        # osc = pyo.SuperSaw(freq=freq, detune=0.0, bal=0.7,  mul=adsr).out()
        # osc = pyo.FM(carrier=freq, ratio=0.5, index=3).out()
        adsr.play()
        active_oscillators[object_id] =(osc, adsr, freq, pan)
       
        # print(f"Started osc {object_id}")

# how do i let the tone trail off without abrupt cutoff?
def stop_osc(object_id):
    if object_id in active_oscillators:
        osc, adsr, freq, pan = active_oscillators[object_id]
        # stop after sound trails out?
        adsr.stop()
        del active_oscillators[object_id]
        # print(f"stopped osc {object_id}")

def pingpong_index(k, n):
    # period is one full trip up and back on scale array
    period = 2 * (n - 1)
    # this wraps i back to 0 after it excedes the lenght of the period
    i = k % period
    # if i is less than len(n) return i going up
    # if i is greater than len(n) return the mirrored value 
    return i if i < n else period - i

def start_stop_osc_for_each_vehicle(detected_vehicles_dict, current_frame_number):
    global lead_note_index
    global bass_note_index
    # current_note_index = (len(C_MAJOR_HZ) + 1) % (last_note_index + 1)
    # print('cni',current_note_index)
    # current_note_hz = C_MAJOR_HZ[current_note_index - 1]
    current_vehicle_array = list(detected_vehicles_dict.keys())
    if len(current_vehicle_array) > 0:
        for i, vehicle_id in enumerate(current_vehicle_array):
            # print('vid',vehicle_id)
            current_vehicle = detected_vehicles_dict[vehicle_id]
            last_recorded_frame = current_vehicle['last_recorded_frame']
            osc_trig = current_vehicle['osc_trig']
            direction_mode = current_vehicle['direction_mode']
            # print(vehicle_id, direction_mode)
            # needs to only add one osc, hence osc trig flip
            # how do i update volume so that it increases on TOWARDS and decreases for AWAY?
            # MAYBE SPLIT THIS UP
            if last_recorded_frame == current_frame_number and not osc_trig:
                if direction_mode == 'AWAY':
                    current_note_index = pingpong_index(lead_note_index, len(C_PENTATONIC_HZ_LEAD))
                    current_note_hz = C_PENTATONIC_HZ_LEAD[current_note_index]
                    start_lead_osc(vehicle_id, current_note_hz)
                    detected_vehicles_dict[vehicle_id]['osc_trig'] = True
                    lead_note_index  += 1
                elif direction_mode == 'TOWARDS':
                    current_note_index = pingpong_index(bass_note_index * step, len(C2_BASS_HZ))
                    current_note_hz = C2_BASS_HZ[current_note_index]
                    start_bass_osc(vehicle_id, current_note_hz)
                    detected_vehicles_dict[vehicle_id]['osc_trig'] = True
                    bass_note_index  += 1

            elif (current_frame_number > last_recorded_frame and osc_trig):
                # fade out before stop?
                stop_osc(vehicle_id)
                detected_vehicles_dict[vehicle_id]['osc_trig'] = False

def modify_active_oscs(detected_vehicles_dict):
    # pan, towards/away volume shift
    for vehicle_id in detected_vehicles_dict:
        current_vehicle = detected_vehicles_dict[vehicle_id]
        current_x = current_vehicle['xy_coords'][-1][0]
        current_y = current_vehicle['xy_coords'][-1][1]
        middle = width / 2
        left = 0
        right = width
        if vehicle_id in active_oscillators.keys():
            current_osc_group = active_oscillators[vehicle_id]
            current_osc = active_oscillators[vehicle_id][0]
            current_pan = active_oscillators[vehicle_id][3]
            current_adsr = active_oscillators[vehicle_id][1]
            # print(current_osc)
            # print(current_adsr)
            # left pan
            if current_x <= middle:
                pan_val = mapV(current_x, left, middle, 0 , .5)
                active_oscillators[vehicle_id][3].value = pan_val
            # right pan
            elif current_x > middle:
                pan_val = mapV(current_x, middle, right, .5 , 1)
                active_oscillators[vehicle_id][3].value = pan_val
            # print(vehicle_id, active_oscillators[vehicle_id][3].value)
            # VOLUME
            if isinstance(current_osc, pyo.SineLoop): # bass
                # print('b',current_adsr.mul)
                new_mul = mapV(current_y,0, height, 0.0, max_bass_mul)
                active_oscillators[vehicle_id][1].mul = new_mul
            elif isinstance(current_osc, pyo.Sine): # lead
                # print('l',current_adsr.mul)
                new_mul = mapV(current_y,0, height, 0.0, max_lead_mul)
                active_oscillators[vehicle_id][1].mul = new_mul
                # print('l2',current_adsr.mul)
pad_chord_array = []

def build_additive_note_group(fundamental):
    # lets say fund is c3 (130.81hz)
    # how to take changing proportions and turn them into active modulation on oscs?
    # could make oscs in a loop
    pad_osc_array = []
    fund_vol = .04


    # fundamental
    fund_adsr  = pyo.Adsr(attack=0.1, decay=0.1, sustain=0.7, release=1.5, dur=0.0, mul=fund_vol)
    # filter add is the lfo center hz, mul is the range in hz from the center that it sweeps
    # lfo filter should go 20hz above and 20 below?
    fund_lfo = pyo.LFO(freq=2, sharp=0.5, type=3, mul=100, add=fundamental)
    fundamental_osc = pyo.Sine(freq=fundamental, mul=fund_adsr)
    fund_filt = pyo.Biquad(fundamental_osc, freq=fund_lfo, q=4, type=0).out() 
    fund_osc_tup = (fund_adsr, fundamental_osc, fund_lfo, fund_filt)
    pad_osc_array.append(fund_osc_tup)


    two_adsr  = pyo.Adsr(attack=0.3, decay=0.3, sustain=0.5, release=0.2, dur=0.0, mul=fund_vol/2)
    # filter add is the lfo center hz, mul is the range in hz from the center that it sweeps
    two_lfo = pyo.LFO(freq=3, sharp=0.5, type=3, mul=100, add=fundamental * 2)
    two_osc = pyo.Sine(freq=fundamental * 2, mul=two_adsr)
    two_filt = pyo.Biquad(two_osc, freq=two_lfo, q=4, type=0).out()
    two_osc_tup = (two_adsr, two_osc, two_lfo, two_filt)
    pad_osc_array.append(two_osc_tup)

    three_adsr  = pyo.Adsr(attack=0.3, decay=0.3, sustain=0.5, release=0.2, dur=0.0, mul=fund_vol/3)
    # filter add is the lfo center hz, mul is the range in hz from the center that it sweeps
    three_lfo = pyo.LFO(freq=4, sharp=0.5, type=3, mul=100, add=fundamental * 3)
    three_osc = pyo.Sine(freq=fundamental * 3, mul=three_adsr)
    three_filt = pyo.Biquad(three_osc, freq=three_lfo, q=4, type=0).out()
    three_osc_tup = (three_adsr, three_osc, three_lfo, three_filt)
    pad_osc_array.append(three_osc_tup)

    four_adsr = pyo.Adsr(attack=0.4, decay=0.3, sustain=0.5, release=0.3, dur=0.0, mul=fund_vol/4)
    four_lfo = pyo.LFO(freq=2.5, sharp=0.5, type=3, mul=100, add=fundamental * 4)
    four_osc = pyo.Sine(freq=fundamental * 4, mul=four_adsr)
    four_filt = pyo.Biquad(four_osc, freq=four_lfo, q=4, type=0).out()
    four_osc_tup = (four_adsr, four_osc, four_lfo, four_filt)
    pad_osc_array.append(four_osc_tup)

    five_adsr = pyo.Adsr(attack=0.5, decay=0.3, sustain=0.5, release=0.3, dur=0.0, mul=fund_vol/5)
    five_lfo = pyo.LFO(freq=3.5, sharp=0.5, type=3, mul=100, add=fundamental * 5)
    five_osc = pyo.Sine(freq=fundamental * 5, mul=five_adsr)
    five_filt = pyo.Biquad(five_osc, freq=five_lfo, q=4, type=0).out()
    five_osc_tup = (five_adsr, five_osc, five_lfo, five_filt)
    pad_osc_array.append(five_osc_tup)

    six_adsr = pyo.Adsr(attack=0.6, decay=0.3, sustain=0.5, release=0.4, dur=0.0, mul=fund_vol/6)
    six_lfo = pyo.LFO(freq=1.8, sharp=0.5, type=3, mul=100, add=fundamental * 6)
    six_osc = pyo.Sine(freq=fundamental * 6, mul=six_adsr)
    six_filt = pyo.Biquad(six_osc, freq=six_lfo, q=4, type=0).out()
    six_osc_tup = (six_adsr, six_osc, six_lfo, six_filt)
    pad_osc_array.append(six_osc_tup)

    seven_adsr = pyo.Adsr(attack=0.7, decay=0.3, sustain=0.5, release=0.4, dur=0.0, mul=fund_vol/7)
    seven_lfo = pyo.LFO(freq=2.2, sharp=0.5, type=3, mul=100, add=fundamental * 7)
    seven_osc = pyo.Sine(freq=fundamental * 7, mul=seven_adsr)
    seven_filt = pyo.Biquad(seven_osc, freq=seven_lfo, q=4, type=0).out()
    seven_osc_tup = (seven_adsr, seven_osc, seven_lfo, seven_filt)
    pad_osc_array.append(seven_osc_tup)

    eight_adsr = pyo.Adsr(attack=0.8, decay=0.3, sustain=0.5, release=0.5, dur=0.0, mul=fund_vol/8)
    eight_lfo = pyo.LFO(freq=2.8, sharp=0.5, type=3, mul=100, add=fundamental * 8)
    eight_osc = pyo.Sine(freq=fundamental * 8, mul=eight_adsr)
    eight_filt = pyo.Biquad(eight_osc, freq=eight_lfo, q=4, type=0).out()
    eight_osc_tup = (eight_adsr, eight_osc, eight_lfo, eight_filt)
    pad_osc_array.append(eight_osc_tup)

    pad_chord_array.append(pad_osc_array)
    

# first note of chord
build_additive_note_group(float(130.81))
build_additive_note_group(float(164.81))
build_additive_note_group(float(220.00))

def play_pad_chord_array(pad_chord_array):
    # print('playing')
    for osc_note_array in pad_chord_array:
        for adsr, osc, lfo, filt in osc_note_array:
            adsr.play()

max_chord_mul = .04
def modify_pad_oscs(px_proportions):
    # print(px_proportions)
    # loop through osc groups (notes) in pad chord array
    for osc_group in pad_chord_array:
        # 8 oscs per note, 8 proportions
        for (adsr, osc, lfo, filt), proportion in zip(osc_group, px_proportions):
            # new_mul = proportion / 100
            # print(adsr, rounded_proportion)
            osc.mul = mapV(proportion, 0, 100, .0, max_chord_mul)
            lfo.freq = mapV(proportion, 0, 100, 2, .1)
            filt.q = mapV(proportion, 0, 100, 1, 10)
            # detune cents?
            # print(osc.mul)

def stop_pad_chord_array(pad_chord_array):
    for osc_note_array in pad_chord_array:
        for adsr, osc, lfo, filt  in osc_note_array:
            adsr.stop()



play_pad_chord_array(pad_chord_array)

def switch_feed(new_index):
    global detected_vehicles_dict
    global active_oscillators
    global pad_chord_array
    global vcap, url_index
    new_cap = cv2.VideoCapture(url_arr[new_index])
    if not new_cap.isOpened():              # keep the old feed if the new one fails
        print("could not open", url_arr[new_index])
        new_cap.release()
        return
    vcap.release()
    vcap = new_cap
    url_index = new_index
    detected_vehicles_dict = {}
    active_oscillators = {}
    pad_chord_array = []

               
show_labels = False 
# video loop 
while(True):
    # log start time
    # do i want to use frames or time for animations? 
    start = time.perf_counter()

    # Capture frame-by-frame
    # ret is 'return' boolean true if captured, false if not
    ret, frame = vcap.read()
    H, W = frame.shape[:2]

    
    if not ret or frame is not None:
        
        # bilateral filter blurs image while preserving edges
        filtered_frame = cv2.bilateralFilter(frame, 15, 50, 50)
        detect_start = perf_counter()
        
            
        result_w_tracking =model.track(
            frame,
            classes=[0,1,2,3,4,5,7],
            conf=.4,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            device = "mps"
        )[0]
        detect_elapsed = perf_counter() - detect_start
        # print(f"obj detect cycle done in {detect_elapsed:0.3f}s.")
        # cache previous frames
        prev_frames_array.append(frame.copy())
        
        # detections_frame = processFrame(filtered_frame, H, W, result_w_tracking)
        create_detected_vehicle_dict(result_w_tracking, current_frame_number)
        clear_expired_detected_objects2(result_w_tracking, detected_vehicles_dict, current_frame_number)
        
        object_ids_array_sorted_close_to_far = create_obj_ids_sorted_arr_close_to_far(width, height, detected_vehicles_dict)
        draw_start = perf_counter()
        image_with_trails = draw_trails1(frame, H, W, object_ids_array_sorted_close_to_far)
        draw_elapsed = perf_counter() - draw_start
        # print(f"draw cycle done in {draw_elapsed:0.3f}s.")

        # labeled_img = draw_labels(image_with_trails, H, W)
        # SOUND
        
        # fade out instead of cutoff would be nice
        start_stop_osc_for_each_vehicle(detected_vehicles_dict, current_frame_number)
        modify_active_oscs(detected_vehicles_dict)
        # print(pad_chord_array)
        # print(current_vehicle_array)
        
        quantize_start =  perf_counter()
        # only update px proportions when yolo runs quickly
        if current_frame_number == 0 or detect_elapsed < .056:
            print("QUANT")
            quantized_frame_pixel_proportions = quantize2(image_with_trails)
        # quantized_frame_pixel_proportions = quantize3(image_with_trails, n_colors=5, size=(64, 36))
        modify_pad_oscs(quantized_frame_pixel_proportions)
        quantize_elapsed = perf_counter() - quantize_start 
        # print(f"quntize px cycle done in {quantize_elapsed:0.3f}s.")
        total_processing_time = detect_elapsed + quantize_elapsed + draw_elapsed
        print(f"total processing time {total_processing_time:0.3f}s.")
        if total_processing_time > (1 / source_frame_rate):
            print('processing time excedes frame interval')
            print(f"obj detect cycle done in {detect_elapsed:0.3f}s.")
            print(f"draw cycle done in {draw_elapsed:0.3f}s.")
            print(f"quntize px cycle done in {quantize_elapsed:0.3f}s.")
        # quantized_img = quantize(image_with_trails)
        if show_labels == False:
            cv2.imshow('frame', image_with_trails)
        elif show_labels == True:
            labeled_img = draw_labels(image_with_trails, H, W)
            cv2.imshow('frame', labeled_img)

       
        # wait only for whatever time is left in this frame's budget
        elapsed = time.perf_counter() - start
        delay_ms = max(1, int((frame_time - elapsed) * 1000))
        # count total frames
        current_frame_number += 1
        # Press q to close the video windows before it ends if you want
        key = cv2.waitKey(1) & 0xFF
        if cv2.waitKey(delay_ms) & key == ord('q'):
            stop_pad_chord_array(pad_chord_array)
            pad_chord_array = []
            active_oscillators = {}
            detected_vehicles_dict = {}
            s.stop()
            s.shutdown()
            break
        elif key == ord('l'):
            show_labels = not show_labels
            print(show_labels)
        elif key == ord('n'):
            stop_pad_chord_array(pad_chord_array)
            pad_chord_array = []
            active_oscillators = {}
            detected_vehicles_dict = {}
            s.stop()
            s.shutdown()
            switch_feed((url_index + 1) % len(url_arr))
            s.boot()
            s.start()
            build_additive_note_group(float(130.81))
            build_additive_note_group(float(164.81))
            build_additive_note_group(float(220.00))
            play_pad_chord_array(pad_chord_array)
    else:
        print("Frame is None")
        break

# When everything done, release the capture
vcap.release()
cv2.destroyAllWindows()
print("Video stop")

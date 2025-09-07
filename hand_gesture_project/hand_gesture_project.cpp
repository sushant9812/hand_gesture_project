#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

// Absolute paths: change according to your Release folder
const string face_cascade_path = "C:/hand_gesture_project/hand_gesture_project/x64/Release/haarcascade_frontalface_default.xml";
const string eye_cascade_path = "C:/hand_gesture_project/hand_gesture_project/x64/Release/haarcascade_eye.xml";
const string smile_cascade_path = "C:/hand_gesture_project/hand_gesture_project/x64/Release/haarcascade_smile.xml";

int main()
{
    CascadeClassifier face_cascade, eye_cascade, smile_cascade;

    if (!face_cascade.load(face_cascade_path)) { cout << "Face cascade error\n"; return -1; }
    if (!eye_cascade.load(eye_cascade_path)) { cout << "Eye cascade error\n"; return -1; }
    if (!smile_cascade.load(smile_cascade_path)) { cout << "Smile cascade error\n"; return -1; }

    VideoCapture cap(0);
    if (!cap.isOpened()) { cout << "Webcam error\n"; return -1; }

    Mat frame, gray;
    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        flip(frame, frame, 1); // mirror
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        // Face detection
        vector<Rect> faces;
        face_cascade.detectMultiScale(gray, faces, 1.1, 4, 0, Size(100, 100));

        for (auto& f : faces) {
            rectangle(frame, f, Scalar(255, 0, 0), 2);
            Mat faceROI = gray(f);

            // Eyes
            vector<Rect> eyes;
            eye_cascade.detectMultiScale(faceROI, eyes, 1.1, 4, 0, Size(20, 20));
            for (auto& e : eyes) {
                Rect eyeRect = e; eyeRect.x += f.x; eyeRect.y += f.y;
                rectangle(frame, eyeRect, Scalar(0, 255, 0), 2);
            }
            if (eyes.size() == 0) putText(frame, "Blink", Point(f.x, f.y - 30),
                FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 0), 2);

            // Smile
            vector<Rect> smiles;
            smile_cascade.detectMultiScale(faceROI, smiles, 1.7, 20, 0, Size(25, 25));
            for (auto& s : smiles) {
                Rect smileRect = s; smileRect.x += f.x; smileRect.y += f.y;
                rectangle(frame, smileRect, Scalar(0, 0, 255), 2);
                putText(frame, "Smile", Point(f.x, f.y - 10), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
            }

            // Head gestures placeholder (simple logic)
            int face_center_x = f.x + f.width / 2;
            int face_center_y = f.y + f.height / 2;
            if (face_center_x < frame.cols / 3) putText(frame, "No", Point(f.x, f.y - 50), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
            else if (face_center_x > 2 * frame.cols / 3) putText(frame, "No", Point(f.x, f.y - 50), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
            if (face_center_y < frame.rows / 3) putText(frame, "Yes", Point(f.x, f.y - 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 0, 255), 2);
            else if (face_center_y > 2 * frame.rows / 3) putText(frame, "Yes", Point(f.x, f.y - 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 0, 255), 2);
        }

        imshow("Hand & Face Gesture Detection", frame);
        if (waitKey(30) == 27) break; // ESC
    }

    cap.release();
    destroyAllWindows();
    return 0;
}

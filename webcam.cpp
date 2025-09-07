#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

int main() {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cout << "Error opening webcam" << endl;
        return -1;
    }

    // Haarcascade classifiers
    CascadeClassifier face_cascade, eye_cascade, smile_cascade;
    if (!face_cascade.load("haarcascade_frontalface_default.xml")) {
        cout << "Error loading face cascade\n";
        return -1;
    }
    if (!eye_cascade.load("haarcascade_eye.xml")) {
        cout << "Error loading eye cascade\n";
        return -1;
    }
    if (!smile_cascade.load("haarcascade_smile.xml")) {
        cout << "Error loading smile cascade\n";
        return -1;
    }

    Mat frame, gray, prevFrame, diff;
    Point lastCenter(0, 0);
    int blinkCount = 0;
    int prevEyeCount = 2;
    string action = "";

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        flip(frame, frame, 1); // mirror view
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        // Face detection
        vector<Rect> faces;
        face_cascade.detectMultiScale(gray, faces, 1.3, 5);

        action = "";

        for (size_t i = 0; i < faces.size(); i++) {
            Rect f = faces[i];
            rectangle(frame, f, Scalar(0, 255, 0), 2);

            // Face center for head movement
            Point center(f.x + f.width / 2, f.y + f.height / 2);

            if (lastCenter.x != 0) {
                int dx = center.x - lastCenter.x;
                int dy = center.y - lastCenter.y;

                if (abs(dy) > 15 && abs(dy) > abs(dx)) action = "YES"; // up-down
                if (abs(dx) > 15 && abs(dx) > abs(dy)) action = "NO";  // left-right
            }
            lastCenter = center;

            // ROI for face
            Mat faceROI = gray(f);

            // Smile detection
            vector<Rect> smiles, eyes;
            smile_cascade.detectMultiScale(faceROI, smiles, 1.7, 20);
            eye_cascade.detectMultiScale(faceROI, eyes);

            if (smiles.size() > 0) {
                if (smiles[0].width > f.width / 3) action = "LAUGH";
                else action = "SMILE";
            }

            // Blink detection
            if (eyes.size() < prevEyeCount && eyes.size() == 0) {
                blinkCount++;
                action = "BLINK";
            }
            prevEyeCount = (int)eyes.size();
        }

        // Hand movement detection (motion)
        if (!prevFrame.empty()) {
            absdiff(gray, prevFrame, diff);
            threshold(diff, diff, 30, 255, THRESH_BINARY);
            int motionPixels = countNonZero(diff);

            if (motionPixels > 5000 && action == "") {
                action = "HAND WAVE";
            }
        }
        gray.copyTo(prevFrame);

        if (action != "") {
            putText(frame, action, Point(50, 50), FONT_HERSHEY_SIMPLEX,
                    1.2, Scalar(0, 0, 255), 3);
        }

        imshow("Multi-Action Recognition", frame);
        if (waitKey(10) == 'q') break;
    }

    return 0;
}

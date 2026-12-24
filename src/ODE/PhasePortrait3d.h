/**
 * @file PhasePortrait3d.h
 * @brief Stateful VTK window for displaying multiple GPU trajectories.
 */

#ifndef PHASE_PORTRAIT_H
#define PHASE_PORTRAIT_H

#include "deviceArrays/headers/Mat.h"

#include <vtkAOSDataArrayTemplate.h>
#include <vtkActor.h>
#include <vtkCallbackCommand.h>
#include <vtkCamera.h>
#include <vtkCellArray.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyLine.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkSmartPointer.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "math/Real3d.h"

/**
 * @brief Owns an interactive VTK window containing multiple trajectories.
 *
 * Each trajectory matrix has three rows and one point per column.
 * draw() adds a curve without removing previous curves.
 * show() starts the blocking interaction loop.
 *
 * All visualization methods must be called on the same GUI thread.
 * CPU visualization storage grows with the curves retained in the window.
 *
 * @tparam Real Coordinate type: float or double.
 */
template<typename Real>
class PhasePortrait {
public:
    /**
     * @brief Creates and connects the window, renderer, and interactor.
     * @param title Window title.
     * @param closeAfterSeconds Seconds show() keeps the window open before it
     *        closes itself; a negative value means it stays until closed by hand.
     *        Zero is rejected.
     *
     * Does not start the event loop. Add curves using draw(), then call show().
     */
    explicit PhasePortrait(const char* title, double closeAfterSeconds)
        : closeAfterSeconds_(checkedCloseAfterSeconds(closeAfterSeconds)) {
        connectWindow(title);
        configureCamera();
    }

    /**
     * @brief Adds a trajectory and renders all retained curves.
     *
     * @param points Three-row GPU matrix with at least two columns.
     * @param handle Stream on which the trajectory is ready or being generated.
     * @param RGB Curve color, each channel in [0, 1].
     * @throws std::invalid_argument If the matrix does not have three rows and at least two columns.
     *
     * Performs one bulk GPU-to-CPU transfer and waits for completion.
     * The matrix may subsequently be reused; VTK owns its CPU snapshot.
     * Reframes the camera to include every curve.
     *
     * @pre Coordinates are finite; the matrix and handle use the same device.
     * @note Does not start the interaction loop. Call show() after adding curves.
     */
    void draw(const Mat<Real>& points, Handle& handle, XYZ<double> RGB) {
        if (points._rows != 3 || points._cols < 2) {
            throw std::invalid_argument("draw requires a three-row trajectory matrix with at least two columns.");
        }
        addCurve(copyPoints(points, handle), RGB);
    }

    /**
     * @brief Adds a trajectory held in host memory and renders all retained curves.
     *
     * @param xyz Coordinates of successive points: x, y, z of the first point, then of the second, and so on.
     * @param RGB Curve color, each channel in [0, 1].
     * @throws std::invalid_argument If there are fewer than two points.
     *
     * Makes no CUDA call, so it is safe in a process that was forked after CUDA was used.
     */
    void draw(const std::vector<Real>& xyz, XYZ<double> RGB) {
        if (xyz.size() < 6 || xyz.size() % 3 != 0) {
            throw std::invalid_argument("draw requires at least two xyz points.");
        }
        auto coordinates = coordinateArrayFor(xyz.size() / 3);
        std::copy(xyz.begin(), xyz.end(), coordinates->GetPointer(0));
        addCurve(pointsHolding(coordinates), RGB);
    }

    /**
     * @brief Starts mouse interaction with the window.
     *
     * Blocks until the window is closed by hand or, when the constructor was
     * given a positive closeAfterSeconds, until that time has passed,
     * whichever comes first. Drag to rotate and scroll to zoom. Add initial
     * curves before calling this method.
     */
    void show() {
        interactor_->Initialize();
        window_->Render();
        const unsigned long timerObserver = closeAfterSeconds_ > 0.0 ? startClosingTimer() : 0;
        interactor_->Start();
        if (timerObserver != 0) {
            interactor_->RemoveObserver(timerObserver);
        }
    }

    /**
     * @brief Removes all curves and renders the empty scene.
     *
     * Releases the renderer's references to the curves and their CPU data.
     * Does not modify any source GPU matrices.
     */
    void clear() {
        renderer_->RemoveAllViewProps();
        window_->Render();
    }

private:
    vtkSmartPointer<vtkRenderer> renderer_;
    vtkSmartPointer<vtkRenderWindow> window_;
    vtkSmartPointer<vtkRenderWindowInteractor> interactor_;
    double closeAfterSeconds_;

    /**
     * @brief Passes on the seconds that show() keeps the window open, after refusing a value that has no meaning.
     * @param closeAfterSeconds Seconds, or a negative number for never.
     * @return closeAfterSeconds.
     * @throws std::invalid_argument If it is zero or not a number.
     */
    static double checkedCloseAfterSeconds(double closeAfterSeconds) {
        if (closeAfterSeconds == 0.0 || closeAfterSeconds != closeAfterSeconds) {
            throw std::invalid_argument("closeAfterSeconds must be positive, or negative for never.");
        }
        return closeAfterSeconds;
    }

    /**
     * @brief Creates the renderer, the window and the interactor, and connects them.
     * @param title Window title.
     */
    void connectWindow(const char* title) {
        renderer_ = vtkSmartPointer<vtkRenderer>::New();
        window_ = vtkSmartPointer<vtkRenderWindow>::New();
        interactor_ = vtkSmartPointer<vtkRenderWindowInteractor>::New();

        renderer_->SetBackground(0.04, 0.05, 0.08);
        window_->SetWindowName(title);
        window_->SetSize(1100, 800);
        window_->AddRenderer(renderer_);
        interactor_->SetRenderWindow(window_);

        vtkNew<vtkInteractorStyleTrackballCamera> style;
        interactor_->SetInteractorStyle(style);
    }

    /**
     * @brief Sets the initial viewing direction with the z axis pointing up.
     */
    void configureCamera() {
        auto* camera = renderer_->GetActiveCamera();
        camera->SetPosition(0.0, -1.0, 0.0);
        camera->SetFocalPoint(0.0, 0.0, 0.0);
        camera->SetViewUp(0.0, 0.0, 1.0);
    }

    /**
     * @brief Makes the interactor stop its loop closeAfterSeconds_ seconds from now.
     * @return The tag of the observer that stops the loop, for removing it afterwards.
     */
    unsigned long startClosingTimer() {
        vtkNew<vtkCallbackCommand> stopLoop;
        stopLoop->SetClientData(interactor_.Get());
        stopLoop->SetCallback([](vtkObject*, unsigned long, void* clientData, void*) {
            static_cast<vtkRenderWindowInteractor*>(clientData)->TerminateApp();
        });
        const unsigned long observerTag = interactor_->AddObserver(vtkCommand::TimerEvent, stopLoop);
        interactor_->CreateOneShotTimer(static_cast<unsigned long>(closeAfterSeconds_ * 1000.0));
        return observerTag;
    }

    /**
     * @brief Makes a VTK coordinate array that holds xyz tuples.
     * @param count The number of points.
     * @return The array, with room for count points.
     */
    static vtkSmartPointer<vtkAOSDataArrayTemplate<Real>> coordinateArrayFor(size_t count) {
        auto coordinates = vtkSmartPointer<vtkAOSDataArrayTemplate<Real>>::New();
        coordinates->SetNumberOfComponents(3);
        coordinates->SetNumberOfTuples(static_cast<vtkIdType>(count));
        return coordinates;
    }

    /**
     * @brief Makes VTK points that retain the coordinates.
     * @param coordinates The xyz tuples.
     * @return Points that share the coordinate array.
     */
    static vtkSmartPointer<vtkPoints> pointsHolding(vtkDataArray* coordinates) {
        auto vertices = vtkSmartPointer<vtkPoints>::New();
        vertices->SetData(coordinates);
        return vertices;
    }

    /**
     * @brief Transfers the matrix directly into VTK-owned CPU coordinates.
     * @param points Validated trajectory matrix.
     * @param handle Transfer stream.
     * @return Points retaining the transferred coordinate array.
     *
     * A host leading dimension of three removes GPU padding and packs xyz
     * tuples. No intermediate coordinate buffer or per-point copy is used.
     */
    vtkSmartPointer<vtkPoints> copyPoints(const Mat<Real>& points, Handle& handle) const {
        auto coordinates = coordinateArrayFor(points._cols);
        points.get(coordinates->GetPointer(0), handle);
        handle.synch();
        coordinates->Modified();
        return pointsHolding(coordinates);
    }

    /**
     * @brief Connects successive samples into one continuous curve.
     * @param vertices Trajectory coordinates.
     * @return Geometry retaining coordinates and connectivity.
     *
     * The loop creates connectivity indices only; coordinates are not copied.
     */
    vtkSmartPointer<vtkPolyData> createCurve(vtkPoints* vertices) const {
        vtkNew<vtkPolyLine> curve;
        const vtkIdType count = vertices->GetNumberOfPoints();

        curve->GetPointIds()->SetNumberOfIds(count);
        for (vtkIdType j = 0; j < count; ++j)
            curve->GetPointIds()->SetId(j, j);

        vtkNew<vtkCellArray> lines;
        lines->InsertNextCell(curve);

        auto geometry = vtkSmartPointer<vtkPolyData>::New();
        geometry->SetPoints(vertices);
        geometry->SetLines(lines);
        return geometry;
    }

    /**
     * @brief Creates a colored, unlit trajectory actor.
     * @param geometry Curve geometry.
     * @param RGB Curve color, each channel in [0, 1].
     * @return Actor retaining its mapper and geometry.
     */
    vtkSmartPointer<vtkActor> createActor(vtkPolyData* geometry, XYZ<double> RGB) const {
        vtkNew<vtkPolyDataMapper> mapper;
        mapper->SetInputData(geometry);

        auto actor = vtkSmartPointer<vtkActor>::New();
        actor->SetMapper(mapper);
        actor->GetProperty()->SetColor(RGB[0], RGB[1], RGB[2]);
        actor->GetProperty()->SetLineWidth(1.5);
        actor->GetProperty()->LightingOff();
        return actor;
    }

    /**
     * @brief Draws a curve through the points, then reframes the camera to include every curve.
     * @param vertices Trajectory coordinates.
     * @param RGB Curve color, each channel in [0, 1].
     */
    void addCurve(vtkPoints* vertices, XYZ<double> RGB) {
        renderer_->AddActor(createActor(createCurve(vertices), RGB));
        renderer_->ResetCamera();
        window_->Render();
    }
};

#endif // PHASE_PORTRAIT_H

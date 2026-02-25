import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from region_based_segmentation.presentation.routing import region_based_segmentation_router
from threshold_based_segmentation.presentation.routing import threshold_base_router

app = FastAPI(title="Image Segmentation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



app.include_router(threshold_base_router,tags=["Threshold Base Segmentation"])
app.include_router(region_based_segmentation_router,tags=["Region Based Segmentation"])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)




#include <iostream>
#include <vector>
#include <stdexcept>

#ifndef MATRIX_H
#define MATRIX_H
using namespace std;
 class Matrix
{
private:
    //declaration of variables for matrix
    vector<vector<double>> data;
    int rows;
    int cols;

public:

    // Creates a 10 x 10 matrix filled with zeros.
    Matrix()
    {

        rows=10;
        cols=10;
        data.resize(rows);
        for(int r=0;r<rows;r++)
        {
                data[r].resize(cols,0.0);
        }
    }

    // Creates a rows x cols matrix filled with zeros.
    Matrix(int rowss,int colss)
    {
        rows=rowss;
        cols=colss;
        data.resize(rows);
        for(int r=0;r<rows;r++)
        {
                data[r].resize(cols,0.0);
        }
    }

    //copy contructor
    // Copy constructor: makes an independent copy of another matrix.
    Matrix(const Matrix& otherMatrix) : rows(otherMatrix.rows), cols(otherMatrix.cols)
    {
        data.resize(rows);
        for (int r = 0; r < rows; r++)
        {
            data[r].resize(cols);
            for (int c = 0; c < cols; c++)
            {
                data[r][c] = otherMatrix.data[r][c];
            }
        }
    }



    //operator overloading
    // Reads one element; throws if the position is outside the matrix.
    const double& operator()(int row,int col) const
    {
        //check if coordinates are within bounds
        if(row<0 || row>=rows || col<0 || col>=cols)
        {
            throw std::out_of_range("indexes out of bounds");
        }
        return data[row][col];
    }

    // Matrix multiplication: each result cell is a row of this matrix dotted with a column of the other.
    const Matrix operator*( Matrix& otherMatrix)
    const{
        if(otherMatrix.rows!=cols)
        {
            throw out_of_range("col b !=  row a");
        }
        // Create a new matrix to store the result
        Matrix result(rows, otherMatrix.cols);

        // Perform matrix multiplication
        for (int r = 0; r < rows; r++) {
            for (int c2 = 0; c2 < otherMatrix.cols; c2++) {
                double sum = 0.0;
                for (int  c1= 0; c1 < cols; c1++) {
                    sum += data[r][c1] * otherMatrix(c1, c2); // Dot product of row r of A and column c of B
                }
                result.setElements(r,c2,sum);
            }
        }

        return result;
    }

    // Adds two matrices of the same size, element by element.
    const Matrix operator+(Matrix& other) const
    {

        if(other.rows!=rows || other.cols!=cols)
        {
            throw invalid_argument("Matrices have different dimensions");
        }

            Matrix result(rows,cols);
            for(int r=0;r<rows;r++)
            {
                for(int c=0;c<cols;c++)
                {
                    result.setElements(r,c,(data[r][c]+other(r,c)));
                }
            }
            return result;
    }




    // Returns the number of rows.
    const int getRows()
    {
        return rows;
    }

    // Returns the number of columns.
    const int getCols()
    {
        return cols;
    }

    // Prints the matrix to the console.
    void print()
    {
        for(int r=0;r<rows;r++)
        {
            for(int c=0;c<cols;c++)
            {
                cout<<data[r][c]<<" ";
            }
            cout<<"\n";
        }
    }

    //setter   for setting elements in matrix
    // Writes one value at row r, column c (no bounds check).
    void setElements(int r,int c,double element)
    {
        data[r][c]=element;
    }

    // Swaps rows and columns of this matrix in place.
    void transpose()
    {
        // Create a temporary matrix to store the transposed data
        vector<vector<double>> TransposedData(cols, vector<double>(rows, 0.0));

        // Fill the transposed matrix
        for (int r = 0; r < cols; r++) {
            for (int c = 0; c < rows; c++) {
                TransposedData[r][c] = data[c][r];
            }
        }

        // Update the original matrix
        data = TransposedData;
        swap(rows, cols); // Swap rows and columns
    }

    // Returns a transposed copy and leaves this matrix unchanged.
    Matrix getTransposed()
     {
        Matrix transposed(cols, rows); // Swap rows and columns
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                transposed.setElements(c, r, data[r][c]);
            }
        }
        return transposed;
    }

};
#endif // MATRIX_H
